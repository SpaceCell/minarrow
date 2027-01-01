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

//! Shared buffer benchmark.
//!
//! Measures cloning and freeing a `SharedBuffer`, and converting it to a `Vec` or a
//! `Vec64`, for each type of memory it can share.
//!
//! # Running
//!
//! ```sh
//! cargo bench --bench shared_buffer
//! ```

use std::hint::black_box;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use minarrow::{SharedBuffer, Vec64};

const BYTES: [u8; 256] = [7; 256];

fn bench_shared_buffer(c: &mut Criterion) {
    let backends: [(&str, fn() -> SharedBuffer); 4] = [
        ("vec", || SharedBuffer::from_vec(BYTES.to_vec())),
        ("vec64", || SharedBuffer::from_vec64(Vec64::from_slice(&BYTES))),
        ("owner", || SharedBuffer::from_owner(BYTES)),
        ("static", || SharedBuffer::from_static(&BYTES)),
    ];

    for (name, create) in backends {
        let buffer = create();
        let mut group = c.benchmark_group(name);
        group.bench_function("clone_and_drop", |b| b.iter(|| black_box(&buffer).clone()));
        group.bench_function("free", |b| b.iter_batched(create, drop, BatchSize::SmallInput));
        group.bench_function("into_vec", |b| {
            b.iter_batched(create, SharedBuffer::into_vec, BatchSize::SmallInput)
        });
        group.bench_function("into_vec64", |b| {
            b.iter_batched(create, SharedBuffer::into_vec64, BatchSize::SmallInput)
        });
        group.finish();
    }
}

criterion_group!(benches, bench_shared_buffer);
criterion_main!(benches);
