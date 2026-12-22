// SPDX-License-Identifier: GPL-3.0-or-later
//! Sums the authored mesh deformations that the variables select on a layer.

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::model::Model;
use crate::value::Value;

pub(crate) type CombinedPatch = [f32; 32];

const ROW_BYTES: usize = 32 * 4;
const MAX_OPERATORS: usize = 1024;
const MAX_SAMPLES: i64 = 65536;

fn required<'a>(record: &'a Value, key: &str) -> Result<&'a Value> {
    record
        .find(key)
        .ok_or_else(|| Error::invalid("missing PSB mesh combinator field"))
}

fn scalar(value: &Value) -> Result<f32> {
    let number = match *value {
        Value::Int(i) => i as f32,
        Value::Real(r) => r as f32,
        _ => return Err(Error::invalid("PSB mesh operator requires a numeric range")),
    };
    if !number.is_finite() {
        return Err(Error::invalid("non-finite PSB mesh range"));
    }
    Ok(number)
}

/// The operator list of a layer, if it has a combinator.
fn operators(layer: &Value) -> Result<Option<&[Value]>> {
    let Some(combinator) = layer.find("meshCombinator").filter(|c| !c.is_null()) else {
        return Ok(None);
    };
    let list = required(combinator, "combinatorList")?
        .as_array()
        .ok_or_else(|| Error::invalid("PSB combinatorList must be an array"))?;
    if list.len() > MAX_OPERATORS {
        return Err(Error::limit("PSB mesh operator count exceeds budget"));
    }
    Ok(Some(list))
}

/// Fractional sample position of `value` among `count` samples.
fn sample_index(begin: f32, end: f32, count: usize, value: f32) -> Result<f32> {
    if !(end > begin && (end - begin).is_finite()) {
        return Err(Error::invalid("invalid PSB mesh operator range"));
    }
    if !value.is_finite() {
        return Err(Error::invalid("non-finite PSB mesh variable"));
    }
    Ok(((value - begin) / (end - begin)).clamp(0.0, 1.0) * (count - 1) as f32)
}

fn variable(variables: &BTreeMap<String, f32>, name: &str) -> f32 {
    variables.get(name).copied().unwrap_or(0.0)
}

fn control_point(bytes: [u8; 4]) -> Result<f32> {
    let v = f32::from_le_bytes(bytes);
    if !v.is_finite() {
        return Err(Error::invalid("non-finite PSB mesh control point"));
    }
    Ok(v)
}

/// `None` clears the dynamic mesh: no combinator, or every operator sits
/// exactly on its neutral sample.
pub(crate) fn combined_patch(
    model: &Model,
    layer: &Value,
    variables: &BTreeMap<String, f32>,
) -> Result<Option<CombinedPatch>> {
    let Some(operations) = operators(layer)? else {
        return Ok(None);
    };
    let mut first = true;
    let mut all_neutral = true;
    let mut result: CombinedPatch = [0.0; 32];
    for op in operations {
        if op
            .find("meshType")
            .is_some_and(|t| !matches!(t, Value::Int(1)))
        {
            return Err(Error::unsupported(
                "unverified PSB raw mesh operator format",
            ));
        }
        let binding = required(op, "variable")?;
        let key = required(binding, "key")?;
        let samples = required(binding, "meshCount")?;
        let reference = required(op, "rawMeshList")?;
        let (Value::String(key), &Value::Int(samples @ 1..)) = (key, samples) else {
            return Err(Error::invalid(
                "invalid PSB mesh operator key or frame count",
            ));
        };
        if samples > MAX_SAMPLES {
            return Err(Error::limit(
                "PSB mesh operator sample count exceeds budget",
            ));
        }
        let &Value::ExtraChunk(chunk) = reference else {
            return Err(Error::unsupported(
                "PSB mesh operator requires v4 extra-resource rows",
            ));
        };
        let raw = model
            .extra_chunks
            .get(chunk as usize)
            .ok_or_else(|| Error::invalid("PSB raw mesh resource index out of bounds"))?;
        let count = samples as usize;
        if raw.len() != count * ROW_BYTES {
            return Err(Error::invalid(
                "PSB mesh operator row count and resource size differ",
            ));
        }

        let begin = scalar(required(binding, "rangeBegin")?)?;
        let end = scalar(required(binding, "rangeEnd")?)?;
        let index = sample_index(begin, end, count, variable(variables, key))?;
        let lower = index as usize;
        let weight = index - lower as f32;
        let exact = weight < f32::EPSILON;
        let neutral = match op.find("neutralIndex") {
            None => None,
            Some(&Value::Int(n)) if n >= -1 && n < samples => Some(n),
            Some(_) => return Err(Error::invalid("invalid PSB mesh operator neutral index")),
        };
        all_neutral = all_neutral && exact && neutral == Some(lower as i64);
        // At the last sample the fraction is zero, so there is no successor to
        // read.
        let row = |sample: usize| raw.chunks_exact(ROW_BYTES).nth(sample);
        let missing = || Error::invalid("PSB mesh operator row is missing");
        let low = row(lower).ok_or_else(missing)?;
        let high = if exact {
            low
        } else {
            row(lower + 1).ok_or_else(missing)?
        };
        let points = low.chunks_exact(4).zip(high.chunks_exact(4));
        for (out, (a, b)) in result.iter_mut().zip(points) {
            let mut v = control_point([a[0], a[1], a[2], a[3]])?;
            if !exact {
                v = v * (1.0 - weight) + control_point([b[0], b[1], b[2], b[3]])? * weight;
            }
            *out = if first { v } else { *out + v };
            if !out.is_finite() {
                return Err(Error::invalid("PSB combined mesh overflow"));
            }
        }
        first = false;
    }
    Ok((!all_neutral).then_some(result))
}

/// Whether any operator moves to another sample position between two sets of
/// variables, even if the two authored meshes are equal.
pub(crate) fn mesh_samples_changed(
    layer: &Value,
    before: &BTreeMap<String, f32>,
    after: &BTreeMap<String, f32>,
) -> Result<bool> {
    let Some(operations) = operators(layer)? else {
        return Ok(false);
    };
    for op in operations {
        let binding = required(op, "variable")?;
        let key = required(binding, "key")?;
        let samples = required(binding, "meshCount")?;
        let (Value::String(key), &Value::Int(samples @ 1..=MAX_SAMPLES)) = (key, samples) else {
            return Err(Error::invalid(
                "invalid PSB mesh operator key or frame count",
            ));
        };
        let old = variable(before, key);
        let new = variable(after, key);
        if old == new {
            continue;
        }
        let begin = scalar(required(binding, "rangeBegin")?)?;
        let end = scalar(required(binding, "rangeEnd")?)?;
        let count = samples as usize;
        if sample_index(begin, end, count, old)? != sample_index(begin, end, count, new)? {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object<const N: usize>(items: [(&str, Value); N]) -> Value {
        Value::Object(items.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
    }

    fn layer() -> Value {
        let binding = object([
            ("key", Value::String("v".into())),
            ("meshCount", Value::Int(2)),
            ("rangeBegin", Value::Int(0)),
            ("rangeEnd", Value::Int(10)),
        ]);
        let op = object([
            ("variable", binding),
            ("rawMeshList", Value::ExtraChunk(0)),
            ("neutralIndex", Value::Int(0)),
        ]);
        let combinator = object([("combinatorList", Value::Array(vec![op]))]);
        object([("meshCombinator", combinator)])
    }

    #[test]
    fn interpolates_rows_and_clears_at_neutral() {
        let mut model = Model::default();
        let rows = [1.0f32; 32].into_iter().chain([3.0; 32]);
        model.extra_chunks = vec![rows.flat_map(f32::to_le_bytes).collect()];
        let mut variables = BTreeMap::new();
        let at = |variables: &BTreeMap<String, f32>| {
            combined_patch(&model, &layer(), variables).unwrap()
        };
        assert_eq!(at(&variables), None);
        variables.insert("v".to_owned(), 5.0);
        assert_eq!(at(&variables), Some([2.0; 32]));
        variables.insert("v".to_owned(), 50.0);
        assert_eq!(at(&variables), Some([3.0; 32]));
        let mut further = variables.clone();
        further.insert("v".to_owned(), 60.0);
        assert!(!mesh_samples_changed(&layer(), &variables, &further).unwrap());
    }
}
