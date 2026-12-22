// SPDX-License-Identifier: GPL-3.0-or-later
//! PSB container parser: header, filters, tables and the value tree.

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::key::{find_key, needs_key};
use crate::mdf::inflate_mdf;
use crate::value::Value;

// Separate budgets cover compact input which expands through repeated child,
// string or resource offsets. They are checked before any reserve or copy.
const MAX_TEXT_LENGTH: usize = 1 << 20;
const MAX_NAME_LENGTH: usize = 4096;
const MAX_TABLE_ITEMS: u64 = 1 << 20;
const V2_HEADER_BYTES: usize = 40;
const V3_HEADER_BYTES: usize = 44;
const V4_HEADER_BYTES: usize = 56;
// Size of one retained node as the reference implementation accounts for it.
const NODE_BYTES: usize = 200;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub max_file_bytes: usize,
    pub max_chunk_bytes: usize,
    pub max_text_bytes: usize,
    pub max_values: usize,
    pub max_depth: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_file_bytes: 256 << 20,
            max_chunk_bytes: 160 << 20,
            max_text_bytes: 32 << 20,
            max_values: 512 << 10,
            max_depth: 128,
        }
    }
}

/// Receives consecutive mutable parts of a private copy of the file.
pub type Filter = Box<dyn FnMut(&mut [u8])>;

#[derive(Default)]
pub struct ParseOptions {
    pub limits: Limits,
    /// Seed of the structure filter.
    pub key: Option<u32>,
    /// Takes precedence over `key`. v2 filters only the body, and only when
    /// a filter or key is given.
    pub filter: Option<Filter>,
    pub accept_mdf: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Document {
    pub root: Value,
    pub chunks: Vec<Vec<u8>>,
    pub extra_chunks: Vec<Vec<u8>>,
    /// Estimate of the memory held by parsed nodes and text.
    pub structure_bytes: usize,
}

/// Parses a plain PSB v2 or little-endian v3/v4 file. Encrypted input needs a
/// filter or a key.
pub fn parse_document(bytes: &[u8], options: &mut ParseOptions) -> Result<Document> {
    read_archive(bytes, options, false).map(|(document, _)| document)
}

/// Like [`parse_document`], but recovers a missing key from the file and
/// also returns string table entry zero when a legacy texture descriptor
/// supplies a non-string type (empty otherwise).
pub(crate) fn read_model_document(
    bytes: &[u8],
    options: &mut ParseOptions,
) -> Result<(Document, String)> {
    read_archive(bytes, options, true)
}

fn read_archive(
    bytes: &[u8],
    options: &mut ParseOptions,
    model: bool,
) -> Result<(Document, String)> {
    if bytes.starts_with(b"mdf\0") {
        if bytes.len() > options.limits.max_file_bytes {
            return Err(Error::limit("MDF file exceeds input budget"));
        }
        if !options.accept_mdf {
            return Err(Error::unsupported("MDF support was not requested"));
        }
        let inflated = inflate_mdf(bytes, options.limits.max_file_bytes)?;
        return read_raw(&inflated, options, model);
    }
    read_raw(bytes, options, model)
}

/// The E-mote structure cipher, an xorshift128 keystream. A residual word that
/// has become zero is consumed even if fewer than four bytes were emitted. The
/// stream persists across filtered sections.
pub(crate) struct StructCrypt {
    x: u32,
    y: u32,
    z: u32,
    w: u32,
    remaining: u32,
}

impl StructCrypt {
    pub(crate) const X: u32 = 123_456_789;

    pub(crate) fn new(seed: u32) -> Self {
        Self {
            x: Self::X,
            y: 362_436_069,
            z: 521_288_629,
            w: seed,
            remaining: 0,
        }
    }

    pub(crate) fn apply(&mut self, data: &mut [u8]) {
        for byte in data {
            if self.remaining == 0 {
                let mut t = self.x ^ (self.x << 11);
                t ^= t >> 8;
                self.x = self.y;
                self.y = self.z;
                self.z = self.w;
                self.w = (self.w ^ (self.w >> 19)) ^ t;
                self.remaining = self.w;
            }
            *byte ^= self.remaining as u8;
            self.remaining >>= 8;
        }
    }
}

/// Little-endian header word. The caller has checked the header length.
pub(crate) fn header32(data: &[u8], field: usize) -> u32 {
    let mut word = [0; 4];
    word.copy_from_slice(&data[field..field + 4]);
    u32::from_le_bytes(word)
}

/// Verifies the v3/v4 header checksum and the body offset. `data` holds at
/// least `header_bytes` bytes.
pub(crate) fn check_header(data: &[u8], header_bytes: usize) -> Result<()> {
    if header_bytes != V2_HEADER_BYTES {
        let (mut a, mut b) = (1u32, 0u32);
        for i in (8..header_bytes).filter(|i| !(40..44).contains(i)) {
            a += u32::from(data[i]);
            b += a;
        }
        if header32(data, 40) != (((b % 65521) << 16) | (a % 65521)) {
            return Err(Error::invalid("PSB header Adler-32 mismatch"));
        }
    }
    let body = header32(data, 8) as usize;
    if body != 0 && (body < header_bytes || body > data.len()) {
        return Err(Error::invalid("invalid PSB body offset"));
    }
    Ok(())
}

/// Header length of a supported version.
pub(crate) fn header_bytes(version: u8) -> Option<usize> {
    match version {
        2 => Some(V2_HEADER_BYTES),
        3 => Some(V3_HEADER_BYTES),
        4 => Some(V4_HEADER_BYTES),
        _ => None,
    }
}

fn read_raw(bytes: &[u8], options: &mut ParseOptions, model: bool) -> Result<(Document, String)> {
    let limits = options.limits;
    if bytes.len() > limits.max_file_bytes {
        return Err(Error::limit("PSB file exceeds input budget"));
    }
    if bytes.len() < 8 || &bytes[..4] != b"PSB\0" {
        return Err(Error::invalid("invalid PSB signature or truncated prefix"));
    }
    let version = bytes[4];
    let header_bytes = match header_bytes(version) {
        Some(n) if bytes[5] == 0 => n,
        _ => return Err(Error::unsupported("unsupported PSB version")),
    };
    let mut key = options.key;
    let stored_flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    if model && options.filter.is_none() {
        if !needs_key(bytes) {
            // Hosts pass one key for all files of a game, plain ones included.
            key = None;
        } else if key.is_none() {
            key = find_key(bytes);
        }
    }
    let has_filter = options.filter.is_some() || key.is_some();
    let flags = match version {
        2 if has_filter => 2,
        2 => 0,
        _ => stored_flags,
    };
    if flags != 0 && flags & 3 == 0 {
        return Err(Error::unsupported("unsupported PSB flags"));
    }
    if flags != 0 && !has_filter {
        return Err(Error::unsupported("PSB requires a structure filter"));
    }
    if bytes.len() < header_bytes {
        return Err(Error::invalid("truncated PSB header"));
    }
    if flags == 0 {
        check_header(bytes, header_bytes)?;
        return Reader::new(bytes, header_bytes, limits).read(model);
    }

    let mut decoded = bytes.to_vec();
    let mut stream = StructCrypt::new(key.unwrap_or(0));
    let mut filter = |data: &mut [u8]| match options.filter.as_mut() {
        Some(custom) => custom(data),
        None => stream.apply(data),
    };
    if flags & 1 != 0 {
        filter(&mut decoded[8..V3_HEADER_BYTES]);
        if version == 4 {
            filter(&mut decoded[V3_HEADER_BYTES..V4_HEADER_BYTES]);
        }
    }
    check_header(&decoded, header_bytes)?;
    if flags & 2 != 0 {
        let begin = header32(&decoded, 8) as usize;
        // The v3 filter ends at the normal chunk index, the v4 filter at the
        // extra chunk index.
        let end = header32(&decoded, if version == 4 { 44 } else { 24 }) as usize;
        if end > decoded.len() || end < begin {
            return Err(Error::invalid("invalid PSB encrypted body range"));
        }
        if begin != 0 {
            filter(&mut decoded[begin..end]);
        } else if version == 2 {
            // v2 keeps a separate, unfiltered header.
            filter(&mut decoded[..end]);
            decoded[..header_bytes].copy_from_slice(&bytes[..header_bytes]);
        }
    }
    if flags & !3 != 0 {
        return Err(Error::unsupported("unsupported PSB flags"));
    }
    decoded[6] = 0;
    Reader::new(&decoded, header_bytes, limits).read(model)
}

fn charge(available: &mut usize, count: usize, message: &'static str) -> Result<()> {
    *available = available
        .checked_sub(count)
        .ok_or_else(|| Error::limit(message))?;
    Ok(())
}

/// Little-endian number of `width` bytes which must end by `end`.
fn number(bytes: &[u8], pos: usize, width: usize, end: usize) -> Result<u64> {
    let data = pos
        .checked_add(width)
        .filter(|&stop| stop <= end)
        .and_then(|stop| bytes.get(pos..stop))
        .ok_or_else(|| Error::invalid("truncated PSB number"))?;
    Ok(data
        .iter()
        .rev()
        .fold(0, |result, &byte| (result << 8) | u64::from(byte)))
}

/// A table of fixed width unsigned integers.
#[derive(Clone, Copy)]
struct Packed {
    count: usize,
    width: usize,
    start: usize,
}

impl Packed {
    fn end(self) -> usize {
        self.start + self.count * self.width
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    header_bytes: usize,
    limits: Limits,
    names: Vec<String>,
    strings: Vec<&'a [u8]>,
    text_left: usize,
    chunk_left: usize,
    values_left: usize,
    chunks: Vec<Vec<u8>>,
    extra_chunks: Vec<Vec<u8>>,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], header_bytes: usize, limits: Limits) -> Self {
        Self {
            bytes,
            header_bytes,
            limits,
            names: Vec::new(),
            strings: Vec::new(),
            text_left: limits.max_text_bytes,
            chunk_left: limits.max_chunk_bytes,
            values_left: limits.max_values,
            chunks: Vec::new(),
            extra_chunks: Vec::new(),
        }
    }

    fn offset(&self, field: usize) -> Result<usize> {
        let raw = number(self.bytes, field, 4, self.header_bytes)? as usize;
        if raw < self.header_bytes || raw > self.bytes.len() {
            return Err(Error::invalid("PSB section offset outside file"));
        }
        Ok(raw)
    }

    fn read(mut self, model: bool) -> Result<(Document, String)> {
        let names = self.offset(12)?;
        let strings = self.offset(16)?;
        let string_data = self.offset(20)?;
        let chunks = self.offset(24)?;
        let lengths = self.offset(28)?;
        let data = self.offset(32)?;
        let root = self.offset(36)?;
        let extended = self.header_bytes == V4_HEADER_BYTES;
        let size = self.bytes.len();
        let (extras, extra_lengths, extra_data) = if extended {
            (self.offset(44)?, self.offset(48)?, self.offset(52)?)
        } else {
            (size, size, size)
        };
        // A section ends at the next distinct header offset. Empty payload
        // sections can share the start of the following table.
        let mut sections = [
            names,
            strings,
            string_data,
            chunks,
            lengths,
            data,
            root,
            extras,
            extra_lengths,
            extra_data,
            size,
        ];
        sections.sort_unstable();
        let end = |start: usize| {
            let next = sections.partition_point(|&s| s <= start);
            sections.get(next).copied().unwrap_or(size)
        };
        self.read_names(names, end(names))?;
        let offsets = self.packed(strings, end(strings))?;
        self.read_strings(offsets, string_data, end(string_data))?;
        if extended {
            let offsets = self.packed(extras, end(extras))?;
            let sizes = self.packed(extra_lengths, end(extra_lengths))?;
            self.extra_chunks = self.read_chunks(offsets, sizes, extra_data, end(extra_data))?;
        }
        let offsets = self.packed(chunks, end(chunks))?;
        let sizes = self.packed(lengths, end(lengths))?;
        self.chunks = self.read_chunks(offsets, sizes, data, end(data))?;
        charge(
            &mut self.values_left,
            1,
            "PSB object tree exceeds node budget",
        )?;
        let root = self.value(root, end(root), 0)?;

        let mut legacy_type = String::new();
        let legacy = model
            && root
                .find("source")
                .and_then(Value::as_object)
                .is_some_and(|sources| {
                    sources.values().any(|source| {
                        matches!(
                            source.find("texture").and_then(|t| t.find("type")),
                            Some(Value::Int(_))
                        )
                    })
                });
        if let Some(first) = self.strings.first().filter(|_| legacy) {
            charge(
                &mut self.text_left,
                first.len(),
                "PSB expanded strings exceed byte budget",
            )?;
            legacy_type = String::from_utf8_lossy(first).into_owned();
        }

        let count = self.limits.max_values - self.values_left;
        let text = self.limits.max_text_bytes - self.text_left;
        let structure_bytes = text
            .checked_mul(2)
            .and_then(|text| count.checked_mul(NODE_BYTES)?.checked_add(text))
            .ok_or_else(|| Error::limit("PSB structure byte count overflow"))?;
        let document = Document {
            root,
            chunks: self.chunks,
            extra_chunks: self.extra_chunks,
            structure_bytes,
        };
        Ok((document, legacy_type))
    }

    fn packed(&self, mut pos: usize, end: usize) -> Result<Packed> {
        let tag = number(self.bytes, pos, 1, end)?;
        pos += 1;
        if !(0x0d..=0x14).contains(&tag) {
            return Err(Error::invalid("invalid PSB packed count type"));
        }
        let count_width = (tag - 0x0c) as usize;
        let count = number(self.bytes, pos, count_width, end)?;
        if count > MAX_TABLE_ITEMS {
            return Err(Error::limit("PSB packed table exceeds entry budget"));
        }
        let count = count as usize;
        pos += count_width;
        let element = number(self.bytes, pos, 1, end)?;
        pos += 1;
        if !(0x0c..=0x14).contains(&element) || (element == 0x0c && count != 0) {
            return Err(Error::invalid("invalid PSB packed element type"));
        }
        let width = (element - 0x0c) as usize;
        if width != 0 && count > (end - pos) / width {
            return Err(Error::invalid("truncated PSB packed table"));
        }
        Ok(Packed {
            count,
            width,
            start: pos,
        })
    }

    fn element(&self, table: Packed, index: u64) -> Result<u64> {
        if index >= table.count as u64 {
            return Err(Error::invalid("PSB table index out of bounds"));
        }
        number(
            self.bytes,
            table.start + index as usize * table.width,
            table.width,
            table.end(),
        )
    }

    /// Names are stored as a double array trie, walked from leaf to root.
    fn read_names(&mut self, start: usize, end: usize) -> Result<()> {
        let bases = self.packed(start, end)?;
        let parents = self.packed(bases.end(), end)?;
        let terminals = self.packed(parents.end(), end)?;
        self.names.reserve(terminals.count);
        for i in 0..terminals.count {
            let terminal = self.element(terminals, i as u64)?;
            let mut node = self.element(parents, terminal)?;
            if self.element(bases, node)? != terminal {
                return Err(Error::invalid("invalid PSB trie terminal"));
            }
            let mut key = Vec::new();
            while node != 0 {
                if key.len() == MAX_NAME_LENGTH {
                    return Err(Error::limit("PSB trie name length or cycle"));
                }
                let parent = self.element(parents, node)?;
                let base = self.element(bases, parent)?;
                if node <= base || node - base > 255 {
                    return Err(Error::invalid("invalid PSB trie edge"));
                }
                key.push((node - base) as u8);
                node = parent;
            }
            charge(
                &mut self.text_left,
                key.len(),
                "PSB name table exceeds byte budget",
            )?;
            key.reverse();
            self.names.push(String::from_utf8_lossy(&key).into_owned());
        }
        Ok(())
    }

    fn read_strings(&mut self, offsets: Packed, data: usize, end: usize) -> Result<()> {
        let pool = self
            .bytes
            .get(data..end)
            .ok_or_else(|| Error::invalid("PSB string offset outside pool"))?;
        self.strings.reserve(offsets.count);
        for i in 0..offsets.count {
            let offset = self.element(offsets, i as u64)?;
            if offset >= pool.len() as u64 {
                return Err(Error::invalid("PSB string offset outside pool"));
            }
            let rest = &pool[offset as usize..];
            let span = rest.len().min(MAX_TEXT_LENGTH + 1);
            let count = rest[..span]
                .iter()
                .position(|&byte| byte == 0)
                .ok_or_else(|| Error::invalid("unterminated or oversized PSB string"))?;
            charge(
                &mut self.text_left,
                count,
                "PSB string table exceeds byte budget",
            )?;
            self.strings.push(&rest[..count]);
        }
        Ok(())
    }

    fn read_chunks(
        &mut self,
        offsets: Packed,
        lengths: Packed,
        data: usize,
        end: usize,
    ) -> Result<Vec<Vec<u8>>> {
        if offsets.count != lengths.count {
            return Err(Error::invalid("PSB resource table count mismatch"));
        }
        let outside = || Error::invalid("PSB resource outside data section");
        let section = self.bytes.get(data..end).ok_or_else(outside)?;
        let size = section.len() as u64;
        let mut chunks = Vec::with_capacity(offsets.count);
        for i in 0..offsets.count {
            let offset = self.element(offsets, i as u64)?;
            let length = self.element(lengths, i as u64)?;
            if offset > size || length > size - offset {
                return Err(outside());
            }
            charge(
                &mut self.chunk_left,
                length as usize,
                "PSB resources exceed byte budget",
            )?;
            chunks.push(section[offset as usize..(offset + length) as usize].to_vec());
        }
        Ok(chunks)
    }

    fn container(
        &mut self,
        dictionary: bool,
        pos: usize,
        end: usize,
        depth: usize,
    ) -> Result<Value> {
        let first = self.packed(pos, end)?;
        let offsets = if dictionary {
            self.packed(first.end(), end)?
        } else {
            first
        };
        if dictionary && offsets.count != first.count {
            return Err(Error::invalid("PSB dictionary count mismatch"));
        }
        charge(
            &mut self.values_left,
            offsets.count,
            "PSB object tree exceeds node budget",
        )?;
        let base = offsets.end();
        let mut starts = Vec::with_capacity(offsets.count);
        for i in 0..offsets.count {
            let offset = self.element(offsets, i as u64)?;
            if offset >= (end - base) as u64 {
                return Err(Error::invalid("PSB child offset outside container"));
            }
            starts.push(base + offset as usize);
        }
        let ordered = starts.is_sorted();
        if !ordered {
            starts.sort_unstable();
        }
        let mut array = Vec::with_capacity(if dictionary { 0 } else { offsets.count });
        let mut object = BTreeMap::new();
        let mut boundary = 0;
        for i in 0..offsets.count {
            let child = if ordered {
                starts[i]
            } else {
                base + self.element(offsets, i as u64)? as usize
            };
            if ordered {
                // Repeated offsets share one physical end and still decode in
                // their original array or dictionary order.
                while boundary != starts.len() && starts[boundary] <= child {
                    boundary += 1;
                }
            } else {
                boundary = starts.partition_point(|&s| s <= child);
            }
            let child_end = starts.get(boundary).copied().unwrap_or(end);
            if dictionary {
                let index = self.element(first, i as u64)?;
                let key = usize::try_from(index)
                    .ok()
                    .and_then(|index| self.names.get(index))
                    .ok_or_else(|| Error::invalid("PSB dictionary name out of bounds"))?
                    .clone();
                charge(
                    &mut self.text_left,
                    key.len(),
                    "PSB keys exceed byte budget",
                )?;
                if object.contains_key(&key) {
                    return Err(Error::invalid("duplicate PSB dictionary key"));
                }
                let value = self.value(child, child_end, depth + 1)?;
                object.insert(key, value);
            } else {
                array.push(self.value(child, child_end, depth + 1)?);
            }
        }
        Ok(if dictionary {
            Value::Object(object)
        } else {
            Value::Array(array)
        })
    }

    fn value(&mut self, mut pos: usize, end: usize, depth: usize) -> Result<Value> {
        if depth > self.limits.max_depth {
            return Err(Error::limit("PSB object tree exceeds depth budget"));
        }
        let tag = number(self.bytes, pos, 1, end)? as u8;
        pos += 1;
        Ok(match tag {
            0x01 => Value::Null,
            0x02 | 0x03 => Value::Bool(tag == 0x02),
            0x04 => Value::Int(0),
            0x05..=0x0c => {
                let width = usize::from(tag - 4);
                let bits = number(self.bytes, pos, width, end)?;
                // Sign extension from `width` bytes.
                let shift = 64 - 8 * width as u32;
                Value::Int(((bits << shift) as i64) >> shift)
            }
            0x15..=0x18 => {
                let index = number(self.bytes, pos, usize::from(tag - 0x14), end)?;
                let text = usize::try_from(index)
                    .ok()
                    .and_then(|index| self.strings.get(index).copied())
                    .ok_or_else(|| Error::invalid("PSB string reference outside table"))?;
                charge(
                    &mut self.text_left,
                    text.len(),
                    "PSB expanded strings exceed byte budget",
                )?;
                Value::String(String::from_utf8_lossy(text).into_owned())
            }
            0x19..=0x1c | 0x22..=0x25 => {
                let extra = tag >= 0x22;
                let width = tag - if extra { 0x21 } else { 0x18 };
                let index = number(self.bytes, pos, usize::from(width), end)?;
                let table = if extra {
                    &self.extra_chunks
                } else {
                    &self.chunks
                };
                if index >= table.len() as u64 {
                    return Err(Error::invalid("PSB resource reference outside table"));
                }
                if extra {
                    Value::ExtraChunk(index as u32)
                } else {
                    Value::Chunk(index as u32)
                }
            }
            0x1d => Value::Real(0.0),
            0x1e => {
                let bits = number(self.bytes, pos, 4, end)? as u32;
                Value::Real(f64::from(f32::from_bits(bits)))
            }
            0x1f => Value::Real(f64::from_bits(number(self.bytes, pos, 8, end)?)),
            0x20 | 0x21 => return self.container(tag == 0x21, pos, end, depth),
            _ => return Err(Error::unsupported("unsupported PSB object type")),
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::error::ErrorKind;

    /// A v2 or v3 file whose root is `{"a": [1, -2, "hi", chunk 0, 1.5]}`.
    pub(crate) fn sample(version: u8) -> Vec<u8> {
        let header = if version == 2 { 40 } else { 44 };
        let mut file = vec![0; header];
        file[..4].copy_from_slice(b"PSB\0");
        file[4] = version;
        let mut offsets = Vec::new();
        let table = |file: &mut Vec<u8>, items: &[u8]| {
            file.extend([0x0d, items.len() as u8, 0x0d]);
            file.extend(items);
        };
        // Trie with the single name "a": the root's base is 1, so "a" leads to
        // node 98, which points at terminal 1 and back.
        offsets.push((12, file.len()));
        let (mut bases, mut parents) = ([0u8; 99], [0u8; 99]);
        bases[0] = 1;
        bases[98] = 1;
        parents[1] = 98;
        table(&mut file, &bases);
        table(&mut file, &parents);
        table(&mut file, &[1]);
        offsets.push((16, file.len()));
        table(&mut file, &[0]);
        offsets.push((20, file.len()));
        file.extend(b"hi\0");
        offsets.push((24, file.len()));
        table(&mut file, &[0]);
        offsets.push((28, file.len()));
        table(&mut file, &[4]);
        offsets.push((32, file.len()));
        file.extend([9, 8, 7, 6]);
        offsets.push((36, file.len()));
        file.push(0x21);
        table(&mut file, &[0]);
        table(&mut file, &[0]);
        file.push(0x20);
        table(&mut file, &[0, 2, 4, 6, 8]);
        file.extend([5, 1, 5, 0xfe, 0x15, 0, 0x19, 0, 0x1e, 0, 0, 0xc0, 0x3f]);
        for (field, offset) in offsets {
            file[field..field + 4].copy_from_slice(&(offset as u32).to_le_bytes());
        }
        if version == 3 {
            let (mut a, mut b) = (1u32, 0u32);
            for &byte in &file[8..40] {
                a += u32::from(byte);
                b += a;
            }
            let sum = ((b % 65521) << 16) | (a % 65521);
            file[40..44].copy_from_slice(&sum.to_le_bytes());
        }
        file
    }

    #[test]
    fn parses_tree_and_chunks() {
        for version in [2, 3] {
            let document = parse_document(&sample(version), &mut ParseOptions::default()).unwrap();
            let items = document.root.find("a").unwrap().as_array().unwrap();
            assert_eq!(
                items,
                [
                    Value::Int(1),
                    Value::Int(-2),
                    Value::String("hi".into()),
                    Value::Chunk(0),
                    Value::Real(1.5),
                ]
            );
            assert_eq!(document.chunks, [vec![9, 8, 7, 6]]);
            assert_eq!(document.structure_bytes, 7 * 200 + 2 * 6);
        }
    }

    #[test]
    fn limits_and_filters() {
        let mut options = ParseOptions::default();
        options.limits.max_values = 5;
        let error = parse_document(&sample(3), &mut options).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Limit);
        let mut encrypted = sample(3);
        encrypted[6] = 1;
        StructCrypt::new(5).apply(&mut encrypted[8..44]);
        let error = parse_document(&encrypted, &mut ParseOptions::default()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        let mut options = ParseOptions {
            key: Some(5),
            ..Default::default()
        };
        assert!(parse_document(&encrypted, &mut options).is_ok());
    }

    #[test]
    fn mutations_do_not_panic() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as usize
        };
        for version in [2, 3] {
            let original = sample(version);
            for i in 0..4000 {
                let mut file = original.clone();
                for _ in 0..1 + random() % 6 {
                    let at = random() % file.len();
                    file[at] = random() as u8;
                }
                if i % 8 == 0 {
                    file.truncate(random() % file.len());
                }
                let _ = parse_document(&file, &mut ParseOptions::default());
            }
        }
    }
}
