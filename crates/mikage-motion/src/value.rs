// SPDX-License-Identifier: GPL-3.0-or-later
use std::collections::BTreeMap;

/// One node of a decoded PSB tree. Saved player states use the same type.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Value {
    #[default]
    Null,
    Bool(bool),
    Int(i64),
    Real(f64),
    String(String),
    /// Index into the document's chunks.
    Chunk(u32),
    /// Index into the document's extra chunks (PSB v4).
    ExtraChunk(u32),
    Array(Vec<Value>),
    Object(BTreeMap<String, Value>),
}

impl Value {
    /// Object member, or `None` if this is not an object or has no such key.
    pub fn find(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(map) => map.get(key),
            _ => None,
        }
    }
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(items) => Some(items),
            _ => None,
        }
    }
    pub fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
        match self {
            Value::Object(map) => Some(map),
            _ => None,
        }
    }
    /// Identity of a node inside an immutable model. Only valid while the
    /// model that owns the node is alive.
    pub(crate) fn id(&self) -> usize {
        self as *const Value as usize
    }
}
