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

//! Buffer benchmark.
//!
//! Measures appending to a `Buffer`, reading its elements, cloning it and freeing it,
//! for buffers that own their memory and buffers that share it.
//!
//! # Running
//!
//! ```sh
//! cargo bench --bench buffer
//! ```

use std::hint::black_box;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use minarrow::{Buffer, SharedBuffer, Vec64};

const N: i64 = 1024;

fn bench_append(c: &mut Criterion) {
    let mut group = c.benchmark_group("append");
    let mut buffer = Buffer::from_vec64(Vec64::with_capacity(N as usize));
    group.bench_function("push", |b| {
        b.iter(|| {
            buffer.clear();
            for i in 0..N {
                buffer.push(black_box(i));
            }
        })
    });

    let values: Vec64<i64> = (0..N).collect();
    group.bench_function("extend_from_slice", |b| {
        b.iter(|| {
            buffer.clear();
            buffer.extend_from_slice(black_box(&values[..64]));
        })
    });
    group.finish();
}

fn bench_storage(c: &mut Criterion) {
    let owned: Buffer<i64> = (0..N).collect();
    // SAFETY: `i64` has no drop logic.
    let shared: Buffer<i64> =
        Buffer::from_shared(unsafe { SharedBuffer::from_vec64_typed::<i64>((0..N).collect()) });
    assert!(owned.is_owned() && shared.is_shared());

    for (name, buffer) in [("owned", owned), ("shared", shared)] {
        let mut group = c.benchmark_group(name);
        group.bench_function("as_slice", |b| b.iter(|| black_box(&buffer).as_slice().len()));
        group.bench_function("index", |b| b.iter(|| black_box(&buffer)[black_box(7)]));
        group.bench_function("sum", |b| b.iter(|| black_box(&buffer).iter().sum::<i64>()));
        group.bench_function("clone", |b| b.iter(|| black_box(&buffer).clone()));
        group.bench_function("free", |b| {
            b.iter_batched(|| buffer.clone(), drop, BatchSize::SmallInput)
        });
        group.finish();
    }
}

fn bench_windows(c: &mut Criterion) {
    // SAFETY: `i64` has no drop logic.
    let mut left: Buffer<i64> =
        Buffer::from_shared(unsafe { SharedBuffer::from_vec64_typed::<i64>((0..N).collect()) });
    let right = left.split_off(N as usize / 2);

    let mut group = c.benchmark_group("windows");
    group.bench_function("adjacent_window", |b| {
        b.iter(|| black_box(&left).adjacent_window(black_box(&right)))
    });
    group.bench_function("shared_parts", |b| {
        b.iter(|| black_box(&right).shared_parts().map(|(_, offset, len)| offset + len))
    });
    group.finish();
}

criterion_group!(benches, bench_append, bench_storage, bench_windows);
criterion_main!(benches);
