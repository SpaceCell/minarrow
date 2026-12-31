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

//! `MetaMap` against `BTreeMap<String, String>` with 1, 10 and 100 entries.
//!
//! Each run applies the operation to every key, in shuffled order, on a batch of
//! maps. The two map types alternate between runs. Reported times are the median and
//! fastest run, in nanoseconds per key. Preparing the maps and text, and dropping the
//! maps afterwards, is not included.
//!
//! # Running
//!
//! ```sh
//! cargo bench --bench meta_map
//! ```

use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use minarrow::MetaMap;

const RUNS: usize = 301;
const KEYS_PER_RUN: usize = 20_000;

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Returns `n` shuffled entries with keys that share a prefix, as metadata keys often do.
fn entries(n: usize) -> Vec<(String, String)> {
    let mut state = 0x9E37_79B9_7F4A_7C15;
    let mut out: Vec<(String, String)> =
        (0..n).map(|i| (format!("column.attribute_{i:03}"), format!("value {i}"))).collect();
    for i in (1..n).rev() {
        out.swap(i, (xorshift(&mut state) % (i as u64 + 1)) as usize);
    }
    out
}

/// Times one run of each operation, in nanoseconds per key.
macro_rules! run_operations {
    ($map:ty, $entries:expr) => {{
        let entries: &[(String, String)] = $entries;
        let n_maps = KEYS_PER_RUN / entries.len();
        let n_keys = (n_maps * entries.len()) as f64;
        let mut maps: Vec<$map> = (0..n_maps).map(|_| <$map>::new()).collect();
        let inputs = vec![entries.to_vec(); n_maps];

        let start = Instant::now();
        for (map, input) in maps.iter_mut().zip(inputs) {
            for (key, value) in input {
                black_box(map.insert(key, value));
            }
        }
        let insert = start.elapsed().as_nanos() as f64 / n_keys;

        let start = Instant::now();
        for map in &maps {
            for (key, _) in entries {
                black_box(map.get(black_box(key.as_str())));
            }
        }
        let get = start.elapsed().as_nanos() as f64 / n_keys;

        let start = Instant::now();
        for map in &mut maps {
            for (key, _) in entries {
                black_box(map.remove(black_box(key.as_str())));
            }
        }
        let remove = start.elapsed().as_nanos() as f64 / n_keys;
        [get, insert, remove]
    }};
}

/// Returns the median and fastest time of one operation.
fn summarise(runs: &[[f64; 3]], operation: usize) -> (f64, f64) {
    let mut times: Vec<f64> = runs.iter().map(|run| run[operation]).collect();
    times.sort_by(f64::total_cmp);
    (times[times.len() / 2], times[0])
}

fn main() {
    println!("ns per key: median (fastest)");
    for n in [1, 10, 100] {
        let entries = entries(n);
        let (mut btree, mut meta) = (Vec::with_capacity(RUNS), Vec::with_capacity(RUNS));
        for run in 0..RUNS {
            if run % 2 == 0 {
                btree.push(run_operations!(BTreeMap<String, String>, &entries));
                meta.push(run_operations!(MetaMap, &entries));
            } else {
                meta.push(run_operations!(MetaMap, &entries));
                btree.push(run_operations!(BTreeMap<String, String>, &entries));
            }
        }
        for (operation, label) in ["get", "insert", "remove"].into_iter().enumerate() {
            let (btree_median, btree_best) = summarise(&btree, operation);
            let (meta_median, meta_best) = summarise(&meta, operation);
            println!(
                "{n:>3} entries  {label:<7} BTreeMap {btree_median:>6.1} ({btree_best:>6.1})   \
                 MetaMap {meta_median:>6.1} ({meta_best:>6.1})   ratio {:.2}",
                meta_median / btree_median
            );
        }
    }
}
