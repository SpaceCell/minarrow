// Copyright 2025-2027 Peter G. Bower. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! # Waiting and waking
//!
//! Puts a thread to sleep until the value at an address changes, and wakes it.
//!
//! The operating system finds the waiting threads by address.
//!
//! | System | Implementation |
//! |---|---|
//! | Linux and Android | `futex` system call |
//! | Windows 8 and later | `WaitOnAddress` |
//! | macOS 14.4 and later, and matching Apple systems | `os_sync_wait_on_address` |
//! | Others, and under Miri | Checks the value between short sleeps |
//!
//! ## Changes
//! - Waiting has no timeout, and only one thread can be woken.
//! - The system functions are declared here, in place of using the `libc` crate.
//! - The calls for Apple systems and the fallback are not part of the standard library's
//!   version.
//!
//! Adapted from the Rust standard library, `std/src/sys/sync/futex/` in
//! `nightly-2026-10-04`. Copyright (c) The Rust Project Contributors, used under the
//! Apache License, Version 2.0.

#[cfg(any(
    miri,
    not(any(
        target_os = "linux",
        target_os = "android",
        target_vendor = "apple",
        all(windows, not(target_vendor = "win7")),
    )),
))]
pub(super) use fallback::{futex_wait, futex_wake};
#[cfg(all(
    not(miri),
    any(
        target_os = "linux",
        target_os = "android",
        target_vendor = "apple",
        all(windows, not(target_vendor = "win7")),
    ),
))]
pub(super) use imp::{futex_wait, futex_wake};

#[cfg(all(not(miri), any(target_os = "linux", target_os = "android")))]
mod imp {
    use std::ffi::{c_int, c_long};
    use std::io::{Error, ErrorKind};
    use std::ptr::{from_ref, null};
    use std::sync::atomic::AtomicU32;
    use std::sync::atomic::Ordering::Relaxed;

    use super::fallback;

    // The standard library links the C library that provides this.
    unsafe extern "C" {
        fn syscall(num: c_long, ...) -> c_long;
    }

    /// Timeout of a wait, as C declares it. Only null pointers to it are used.
    #[repr(C)]
    struct Timespec {
        tv_sec: c_long,
        tv_nsec: c_long,
    }

    /// Number of the `futex` system call, where it is known for the processor.
    const SYS_FUTEX: Option<c_long> = if cfg!(target_arch = "x86_64") {
        // The x32 ABI sets one more bit.
        Some(if cfg!(target_pointer_width = "32") { 0x4000_0000 + 202 } else { 202 })
    } else if cfg!(any(
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "loongarch64",
    )) {
        Some(98)
    } else if cfg!(any(target_arch = "x86", target_arch = "arm")) {
        Some(240)
    } else if cfg!(any(target_arch = "powerpc", target_arch = "powerpc64")) {
        Some(221)
    } else if cfg!(target_arch = "s390x") {
        Some(238)
    } else if cfg!(target_arch = "riscv32") {
        Some(422)
    } else {
        None
    };

    const FUTEX_WAIT: c_int = 0;
    const FUTEX_WAKE: c_int = 1;
    const FUTEX_PRIVATE_FLAG: c_int = 128;

    /// Waits for a `futex_wake` operation to wake us.
    ///
    /// Returns immediately if the futex doesn't hold the expected value.
    pub(in super::super) fn futex_wait(futex: &AtomicU32, expected: u32) {
        let Some(sys_futex) = SYS_FUTEX else {
            return fallback::futex_wait(futex, expected);
        };
        loop {
            // No need to wait if the value already changed.
            if futex.load(Relaxed) != expected {
                return;
            }

            // SAFETY: the address is valid, and a null timeout waits until woken.
            let r = unsafe {
                syscall(
                    sys_futex,
                    from_ref(futex).cast::<u32>(),
                    FUTEX_WAIT | FUTEX_PRIVATE_FLAG,
                    expected,
                    null::<Timespec>(),
                )
            };

            // Wait again if a signal interrupted the call.
            if r < 0 && Error::last_os_error().kind() == ErrorKind::Interrupted {
                continue;
            }
            return;
        }
    }

    /// Wakes up one thread that's blocked on `futex_wait` on this futex.
    pub(in super::super) fn futex_wake(futex: &AtomicU32) {
        let Some(sys_futex) = SYS_FUTEX else {
            return fallback::futex_wake(futex);
        };
        let op = FUTEX_WAKE | FUTEX_PRIVATE_FLAG;
        // SAFETY: the address is only used to find the waiting threads.
        unsafe { syscall(sys_futex, from_ref(futex).cast::<u32>(), op, 1 as c_int) };
    }
}

#[cfg(all(not(miri), windows, not(target_vendor = "win7")))]
mod imp {
    use std::ffi::c_void;
    use std::ptr::from_ref;
    use std::sync::atomic::AtomicU32;

    const INFINITE: u32 = u32::MAX;

    #[cfg_attr(
        not(target_arch = "x86"),
        link(
            name = "api-ms-win-core-synch-l1-2-0.dll",
            kind = "raw-dylib",
            modifiers = "+verbatim"
        )
    )]
    #[cfg_attr(
        target_arch = "x86",
        link(
            name = "api-ms-win-core-synch-l1-2-0.dll",
            kind = "raw-dylib",
            modifiers = "+verbatim",
            import_name_type = "undecorated"
        )
    )]
    unsafe extern "system" {
        fn WaitOnAddress(
            address: *const c_void,
            compareaddress: *const c_void,
            addresssize: usize,
            dwmilliseconds: u32,
        ) -> i32;
        fn WakeByAddressSingle(address: *const c_void);
    }

    /// Waits for a `futex_wake` operation to wake us.
    ///
    /// Returns immediately if the futex doesn't hold the expected value.
    pub(in super::super) fn futex_wait(futex: &AtomicU32, expected: u32) {
        // SAFETY: both addresses are valid for reads of 4 bytes.
        unsafe {
            WaitOnAddress(
                from_ref(futex).cast(),
                from_ref(&expected).cast(),
                size_of::<u32>(),
                INFINITE,
            )
        };
    }

    /// Wakes up one thread that's blocked on `futex_wait` on this futex.
    pub(in super::super) fn futex_wake(futex: &AtomicU32) {
        // SAFETY: the address is only used to find the waiting threads.
        unsafe { WakeByAddressSingle(from_ref(futex).cast()) };
    }
}

#[cfg(all(not(miri), target_vendor = "apple"))]
mod imp {
    use std::ffi::{c_char, c_int, c_void};
    use std::io::{Error, ErrorKind};
    use std::mem::transmute;
    use std::ptr::{from_ref, without_provenance_mut};
    use std::sync::OnceLock;
    use std::sync::atomic::AtomicU32;
    use std::sync::atomic::Ordering::Relaxed;

    use super::fallback;

    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    const RTLD_DEFAULT: isize = -2;

    type WaitOnAddress = unsafe extern "C" fn(*mut c_void, u64, usize, u32) -> c_int;
    type WakeByAddressAny = unsafe extern "C" fn(*mut c_void, usize, u32) -> c_int;

    /// The system's functions, or `None` where it does not provide them.
    fn functions() -> Option<(WaitOnAddress, WakeByAddressAny)> {
        static FUNCTIONS: OnceLock<Option<(WaitOnAddress, WakeByAddressAny)>> = OnceLock::new();
        // SAFETY: the types match the declarations in `os/os_sync_wait_on_address.h`.
        *FUNCTIONS.get_or_init(|| unsafe {
            let handle = without_provenance_mut(RTLD_DEFAULT as usize);
            let wait = dlsym(handle, c"os_sync_wait_on_address".as_ptr());
            let wake = dlsym(handle, c"os_sync_wake_by_address_any".as_ptr());
            if wait.is_null() || wake.is_null() {
                return None;
            }
            Some((
                transmute::<*mut c_void, WaitOnAddress>(wait),
                transmute::<*mut c_void, WakeByAddressAny>(wake),
            ))
        })
    }

    /// Waits for a `futex_wake` operation to wake us.
    ///
    /// Returns immediately if the futex doesn't hold the expected value.
    pub(in super::super) fn futex_wait(futex: &AtomicU32, expected: u32) {
        let Some((wait, _)) = functions() else {
            return fallback::futex_wait(futex, expected);
        };
        loop {
            // No need to wait if the value already changed.
            if futex.load(Relaxed) != expected {
                return;
            }

            let address = from_ref(futex).cast_mut().cast();
            // SAFETY: the address is valid for reads of 4 bytes.
            let r = unsafe { wait(address, expected as u64, size_of::<u32>(), 0) };

            // Wait again if a signal interrupted the call.
            if r < 0 && Error::last_os_error().kind() == ErrorKind::Interrupted {
                continue;
            }
            return;
        }
    }

    /// Wakes up one thread that's blocked on `futex_wait` on this futex.
    pub(in super::super) fn futex_wake(futex: &AtomicU32) {
        let Some((_, wake)) = functions() else {
            return fallback::futex_wake(futex);
        };
        // SAFETY: the address is only used to find the waiting threads.
        unsafe { wake(from_ref(futex).cast_mut().cast(), size_of::<u32>(), 0) };
    }
}

/// Waits by checking the value between short sleeps.
#[cfg(any(test, miri, not(all(windows, not(target_vendor = "win7")))))]
pub(super) mod fallback {
    use std::sync::atomic::AtomicU32;
    use std::sync::atomic::Ordering::Relaxed;
    use std::thread::sleep;
    use std::time::Duration;

    const FIRST_SLEEP: Duration = Duration::from_micros(10);
    const LONGEST_SLEEP: Duration = Duration::from_millis(1);

    /// Waits until the futex doesn't hold the expected value. Each sleep is
    /// twice as long as the one before it, up to a limit.
    pub(in super::super) fn futex_wait(futex: &AtomicU32, expected: u32) {
        let mut duration = FIRST_SLEEP;
        while futex.load(Relaxed) == expected {
            sleep(duration);
            duration = (duration * 2).min(LONGEST_SLEEP);
        }
    }

    /// Does nothing, because waiting threads check the value themselves.
    pub(in super::super) fn futex_wake(_futex: &AtomicU32) {}
}
