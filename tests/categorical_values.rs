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

//! Tests that the values of a categorical dictionary can be read and edited with public
//! types only.

use std::collections::{HashMap, HashSet};

use minarrow::{CategoricalArray, vec64};

fn array() -> CategoricalArray<u32> {
    CategoricalArray::from_values(["apple", "zebra", "apple", "naïve 東京"])
}

#[test]
fn values_are_read_as_strings() {
    let arr = array();
    let values = arr.unique_values();

    assert_eq!(values.len(), 3);
    assert!(!values.is_empty());
    assert!(CategoricalArray::<u32>::default().unique_values().is_empty());

    let first: &str = &values[0];
    assert_eq!(first, "apple");
    assert_eq!(values[1], "zebra");
    let text: Option<&str> = values.get(2).map(|value| value.as_str());
    assert_eq!(text, Some("naïve 東京"));
    assert!(values.get(3).is_none());
    assert_eq!(values.first().unwrap(), "apple");

    let mut lengths = Vec::new();
    for value in values {
        lengths.push(value.len());
    }
    assert_eq!(lengths, [5, 5, 13]);
    assert_eq!(values.iter().map(|value| value.to_uppercase()).next().unwrap(), "APPLE");
    assert_eq!(values.iter().rev().count(), 3);
    assert_eq!(format!("{} {:?}", values[0], values[1]), "apple \"zebra\"");
}

#[test]
fn values_are_searched_by_text() {
    let arr = array();
    let values = arr.unique_values();
    assert!(values.contains("zebra"));
    assert!(values.contains(&"zebra"));
    assert!(values.contains(&"zebra".to_string()));
    assert!(!values.contains("Zebra"));
    assert_eq!(values.iter().position(|value| value == "zebra"), Some(1));
    assert_eq!(values.iter().position(|value| value.starts_with("naïve")), Some(2));

    let codes: HashMap<&str, usize> =
        values.iter().enumerate().map(|(code, value)| (value.as_str(), code)).collect();
    assert_eq!(codes["zebra"], 1);
    let set: HashSet<String> = values.iter().cloned().collect();
    assert!(set.contains("apple"));
}

#[test]
fn values_compare_with_lists_of_strings() {
    let arr = array();
    let values = arr.unique_values();
    let strings = ["apple", "zebra", "naïve 東京"].map(String::from);
    assert_eq!(values, &["apple", "zebra", "naïve 東京"]);
    assert_eq!(values, &strings);
    assert_eq!(values, &strings.to_vec());
    assert_eq!(values, strings.to_vec());
    assert_eq!(values, strings.as_slice());
    assert_eq!(values, array().unique_values());
    assert_ne!(values, &["apple"]);
}

#[test]
fn values_convert_to_owned_strings() {
    fn total(values: &[String]) -> usize {
        values.iter().map(String::len).sum()
    }
    let arr = array();
    let owned: Vec<String> = arr.unique_values().to_vec();
    assert_eq!(owned, ["apple", "zebra", "naïve 東京"]);
    assert_eq!(total(&owned), 23);
    let one: String = arr.unique_values()[1].clone();
    assert_eq!(one, "zebra");
    let owned: Vec<String> = arr.values_iter().cloned().collect();
    assert_eq!(owned.len(), 3);

    // The strings can be used to build another array.
    let copy = CategoricalArray::<u32>::new(vec64![2u32, 0], owned.into(), None);
    assert_eq!(copy.get_str(0), Some("naïve 東京"));
}

#[test]
fn values_are_edited() {
    let mut arr = array();
    for value in arr.values_iter_mut() {
        value.make_ascii_uppercase();
    }
    assert_eq!(arr.unique_values(), &["APPLE", "ZEBRA", "NAïVE 東京"]);

    let mut values = arr.values_iter_mut();
    *values.next().unwrap() = "from a &str".into();
    *values.next().unwrap() = String::from("from a String").into();
    let last = values.next().unwrap();
    let mut text = String::from(std::mem::take(last));
    text.push_str("_longer");
    *last = text.into();
    assert_eq!(arr.unique_values(), &["from a &str", "from a String", "NAïVE 東京_longer"]);
    assert_eq!(arr.get_str(2), Some("from a &str"));
}

#[cfg(not(feature = "shared_dict"))]
#[test]
fn the_field_is_read_and_changed() {
    let mut arr = array();
    assert_eq!(arr.unique_values[0], "apple");
    arr.unique_values.push("new".into());
    arr.unique_values[0] = String::from("first").into();
    assert_eq!(arr.unique_values(), &["first", "zebra", "naïve 東京", "new"]);
}

#[cfg(feature = "shared_dict")]
#[test]
fn values_of_a_dictionary_are_read_and_edited() {
    use minarrow::Dictionary;

    let mut dictionary: Dictionary<u32> = Dictionary::from_iter(["a", "b"]);
    assert_eq!(dictionary.values(), &["a", "b"]);
    for value in dictionary.try_values_iter_mut().unwrap() {
        *value = format!("{value}2").into();
    }
    assert!(dictionary.values().contains("b2"));
    let owned: Vec<String> = dictionary.values().to_vec();
    assert_eq!(owned, ["a2", "b2"]);
}
