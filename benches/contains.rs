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

//! Substring search benchmark for 10 million rows per dataset.
//!
//! Compares the kernels with per-row `str::contains` on decimal strings,
//! mixed-case labels and categorical codes backed by 1,000 entries.
//! Case-insensitive baseline timings include lowercasing the input column.
//! Reported times are medians of five runs.
//!
//! # Running
//!
//! ```sh
//! cargo bench --bench contains
//! cargo bench --bench contains --features str_arithmetic
//! ```

use std::fmt::Write;
use std::hint::black_box;
use std::time::{Duration, Instant};

use minarrow::kernels::string::{contains_dict, contains_str, to_lowercase_dict, to_lowercase_str};
use minarrow::{Bitmask, BooleanArray, CategoricalArray, Integer, MaskedArray, StringArray, Vec64};

const N_ROWS: usize = 10_000_000;
const N_ENTRIES: usize = 1_000;
const RUNS: usize = 5;

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn number_rows() -> StringArray<u32> {
    let mut state = 0x9E37_79B9_7F4A_7C15;
    let mut text = String::with_capacity(N_ROWS * 9);
    let mut offsets = Vec64::<u32>::with_capacity(N_ROWS + 1);
    offsets.push(0);
    for _ in 0..N_ROWS {
        write!(text, "{}", xorshift(&mut state) % 100_000_000).unwrap();
        offsets.push(text.len() as u32);
    }
    StringArray::from_parts(offsets, Vec64::from_slice(text.as_bytes()), None)
}

fn mixed_case_rows() -> StringArray<u32> {
    let mut state = 0x1234_5678_9ABC_DEF1;
    let mut text = String::with_capacity(N_ROWS * 16);
    let mut offsets = Vec64::<u32>::with_capacity(N_ROWS + 1);
    offsets.push(0);
    for _ in 0..N_ROWS {
        let n = xorshift(&mut state);
        let region = ["North", "SOUTH", "east"][(n % 3) as usize];
        write!(text, "{region} Item-{}", n % 100_000).unwrap();
        offsets.push(text.len() as u32);
    }
    StringArray::from_parts(offsets, Vec64::from_slice(text.as_bytes()), None)
}

fn categorical_rows() -> CategoricalArray<u32> {
    let mut state = 0x2545_F491_4F6C_DD1D;
    let entries: Vec64<String> = (0..N_ENTRIES)
        .map(|i| {
            format!(
                "Region {} Account-{}",
                ["North", "SOUTH", "east"][i % 3],
                i * 37
            )
        })
        .collect();
    let codes: Vec64<u32> = (0..N_ROWS)
        .map(|_| (xorshift(&mut state) % N_ENTRIES as u64) as u32)
        .collect();
    CategoricalArray::new(codes, entries, None)
}

fn row_loop_str<T: Integer>(arr: &StringArray<T>, pattern: &str) -> BooleanArray<()> {
    let len = arr.len();
    let mut bits = Bitmask::new_set_all(len, false);
    for i in 0..len {
        let valid = arr.null_mask.as_ref().map_or(true, |m| m.get(i));
        if valid && arr.get_str(i).unwrap_or("").contains(pattern) {
            bits.set(i, true);
        }
    }
    BooleanArray::new(bits, None)
}

fn row_loop_dict<T: Integer>(arr: &CategoricalArray<T>, pattern: &str) -> BooleanArray<()> {
    let len = arr.len();
    let mut bits = Bitmask::new_set_all(len, false);
    for i in 0..len {
        let valid = arr.null_mask.as_ref().map_or(true, |m| m.get(i));
        if valid && arr.get_str(i).unwrap_or("").contains(pattern) {
            bits.set(i, true);
        }
    }
    BooleanArray::new(bits, None)
}

fn median(mut f: impl FnMut() -> BooleanArray<()>) -> (Duration, usize) {
    let mut times = Vec::with_capacity(RUNS);
    let mut hits = 0;
    for _ in 0..RUNS {
        let start = Instant::now();
        let out = black_box(f());
        times.push(start.elapsed());
        hits = out.data.count_ones();
    }
    times.sort();
    (times[RUNS / 2], hits)
}

fn report(label: &str, baseline: (Duration, usize), kernel: (Duration, usize)) {
    assert_eq!(baseline.1, kernel.1, "{label}: match counts differ");
    println!(
        "{label:<40} per-row {:>9.1} ms   kernel {:>8.1} ms   {:>5.1}x   {} matches",
        baseline.0.as_secs_f64() * 1e3,
        kernel.0.as_secs_f64() * 1e3,
        baseline.0.as_secs_f64() / kernel.0.as_secs_f64(),
        kernel.1
    );
}

fn main() {
    #[cfg(feature = "memchr")]
    println!("finder: memchr::memmem");
    #[cfg(not(feature = "memchr"))]
    println!("finder: str::find");

    let numbers = number_rows();
    let window = (&numbers, 0, numbers.len());
    for pattern in ["203", "9999999", "x"] {
        report(
            &format!("String32 {pattern:?}"),
            median(|| row_loop_str(&numbers, pattern)),
            median(|| contains_str(window, pattern, false).unwrap()),
        );
    }

    let categorical = categorical_rows();
    let window = (&categorical, 0, categorical.len());
    for pattern in ["Account-203", "south"] {
        report(
            &format!("Categorical32 {pattern:?}"),
            median(|| row_loop_dict(&categorical, pattern)),
            median(|| contains_dict(window, pattern, false).unwrap()),
        );
    }
    report(
        "Categorical32 \"south\" case-insensitive",
        median(|| {
            let lowered = to_lowercase_dict((&categorical, 0, N_ROWS)).unwrap();
            row_loop_dict(&lowered, "south")
        }),
        median(|| contains_dict(window, "SOUTH", true).unwrap()),
    );

    let mixed = mixed_case_rows();
    let window = (&mixed, 0, mixed.len());
    report(
        "String32 \"item-203\" case-insensitive",
        median(|| row_loop_str(&to_lowercase_str(window).unwrap(), "item-203")),
        median(|| contains_str(window, "ITEM-203", true).unwrap()),
    );
}
