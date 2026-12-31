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

//! Array view benchmark.
//!
//! Measures creating, cloning and slicing each view type, along with the first
//! null count and a cached null count. Creating, cloning and slicing include
//! the reference count updates on the backing array.
//!
//! # Running
//!
//! ```sh
//! cargo bench --bench array_views
//! cargo bench --bench array_views --features datetime
//! ```

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use minarrow::{
    ArrayV, BooleanArrayV, NumericArrayV, TextArrayV, arr_bool_opt, arr_i32_opt, arr_str32_opt,
};
#[cfg(feature = "datetime")]
use minarrow::{Dt, TemporalArrayV, arr_dt64_opt};

/// Benchmarks one view type over a window of six rows that includes one null.
macro_rules! bench_view {
    ($c:expr, $view:ident, $array:expr) => {{
        let array = $array;
        let uncounted = $view::new(array.clone(), 1, 6);
        let counted = $view::new(array.clone(), 1, 6);
        assert_eq!(counted.null_count(), 1);

        let mut group = $c.benchmark_group(stringify!($view));
        group.bench_function("new", |b| {
            b.iter(|| $view::new(black_box(&array).clone(), black_box(1), black_box(6)))
        });
        group.bench_function("new_nc", |b| {
            b.iter(|| {
                $view::new_nc(black_box(&array).clone(), black_box(1), black_box(6), black_box(1))
            })
        });
        group.bench_function("clone_uncounted", |b| b.iter(|| black_box(&uncounted).clone()));
        group.bench_function("clone_counted", |b| b.iter(|| black_box(&counted).clone()));
        group.bench_function("slice", |b| {
            b.iter(|| black_box(&counted).slice(black_box(1), black_box(4)))
        });
        group.bench_function("null_count_first", |b| {
            b.iter(|| {
                $view::new(black_box(&array).clone(), black_box(1), black_box(6)).null_count()
            })
        });
        group.bench_function("null_count_cached", |b| b.iter(|| black_box(&counted).null_count()));
        group.finish();
    }};
}

fn bench_array_views(c: &mut Criterion) {
    let ints = arr_i32_opt![Some(1), Some(2), None::<i32>, Some(4), Some(5), Some(6), Some(7), Some(8)];
    bench_view!(c, NumericArrayV, ints.num());
    bench_view!(c, ArrayV, ints);

    let text = arr_str32_opt![
        Some("a"), Some("b"), None::<&str>, Some("d"), Some("e"), Some("f"), Some("g"), Some("h")
    ];
    bench_view!(c, TextArrayV, text.str());

    let bools = arr_bool_opt![
        Some(true), Some(false), None::<bool>, Some(true), Some(false), Some(true), Some(false),
        Some(true)
    ];
    bench_view!(c, BooleanArrayV, bools.bool());

    #[cfg(feature = "datetime")]
    {
        let dates = arr_dt64_opt![
            Dt::Date64; Some(1), Some(2), None::<i64>, Some(4), Some(5), Some(6), Some(7), Some(8)
        ];
        bench_view!(c, TemporalArrayV, dates.dt());
    }
}

criterion_group!(benches, bench_array_views);
criterion_main!(benches);
