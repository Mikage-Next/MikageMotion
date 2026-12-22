// SPDX-License-Identifier: GPL-3.0-or-later
//! Recovers the structure filter seed from an encrypted file.

use std::borrow::Cow;

use crate::document::{check_header, header32, header_bytes, Limits, StructCrypt};
use crate::mdf::inflate_mdf;

/// Tag of an unsigned number of one byte. Longer ones follow it.
const NUMBER: u8 = 0x0d;
const OBJECT: u8 = 0x21;
/// More names than any model has.
const MAX_NAME_NODES: u32 = 1 << 15;

/// Unwraps an MDF file.
fn unwrap(bytes: &[u8]) -> Cow<'_, [u8]> {
    if bytes.starts_with(b"mdf\0") {
        if let Ok(inflated) = inflate_mdf(bytes, Limits::default().max_file_bytes) {
            return Cow::Owned(inflated);
        }
    }
    Cow::Borrowed(bytes)
}

/// Whether a PSB, possibly in an MDF wrapper, needs a key. v2 files have no
/// flag for it, so their first bytes decide.
pub fn is_encrypted(bytes: &[u8]) -> bool {
    needs_key(&unwrap(bytes))
}

pub(crate) fn needs_key(bytes: &[u8]) -> bool {
    if bytes.len() < 40 || &bytes[..4] != b"PSB\0" {
        return false;
    }
    if bytes[4] != 2 {
        return bytes[6] & 3 != 0;
    }
    let at = |field| bytes.get(header32(bytes, field) as usize);
    at(36) != Some(&OBJECT) || !at(12).is_some_and(|tag| (NUMBER..NUMBER + 4).contains(tag))
}

/// The seed of an encrypted file: from its header, or else from its body.
pub fn find_key(bytes: &[u8]) -> Option<u32> {
    let bytes = &unwrap(bytes);
    find_header_key(bytes).or_else(|| find_body_key(bytes))
}

/// For files with a plain header. The body starts with the name table, whose
/// first array begins with a tag, a count and another tag. Trying every count
/// gives the first keystream word, and with it a seed to verify.
fn find_body_key(bytes: &[u8]) -> Option<u32> {
    let plain_header = bytes.len() >= 44 && bytes[6] & 1 == 0;
    if !plain_header || !matches!(bytes[4], 2..=4) || !needs_key(bytes) {
        return None;
    }
    let begin = header32(bytes, 8) as usize;
    let end = header32(bytes, if bytes[4] == 4 { 44 } else { 24 }) as usize;
    if begin == 0 || begin != header32(bytes, 12) as usize {
        return None;
    }
    let body = bytes.get(begin..end).filter(|b| b.len() >= 16)?;
    let mut t = StructCrypt::X ^ (StructCrypt::X << 11);
    t ^= t >> 8;
    let first = header32(body, 0);
    let test = |plain: u32, mask: u32| {
        let mixed = ((first ^ plain) & mask) ^ t;
        let seed = mixed ^ (mixed >> 19);
        name_table_verifies(body, seed).then_some(seed)
    };
    for count in 1..MAX_NAME_NODES {
        // The entries take one to three bytes, the count one or two.
        for tag in (NUMBER..NUMBER + 3).map(u32::from) {
            // See `find_header_key` about the shorter word.
            let found = if count < 256 {
                let plain = u32::from(NUMBER) | count << 8 | tag << 16;
                let mut entries = 0..256;
                test(plain, 0x00ff_ffff)
                    .or_else(|| entries.find_map(|entry| test(plain | entry << 24, u32::MAX)))
            } else {
                let plain = u32::from(NUMBER + 1) | count << 8 | tag << 24;
                test(plain, u32::MAX).or_else(|| test(plain, 0x00ff_ffff))
            };
            if found.is_some() {
                return found;
            }
        }
    }
    None
}

/// Whether `body` starts with the three arrays of a name table under `seed`.
fn name_table_verifies(body: &[u8], seed: u32) -> bool {
    let mut stream = StructCrypt::new(seed);
    let mut position = 0;
    let mut read = |width: usize| -> Option<u32> {
        let mut word = [0; 4];
        let source = body.get(position..position + width)?;
        word[..width].copy_from_slice(source);
        stream.apply(&mut word[..width]);
        position += width;
        Some(u32::from_le_bytes(word))
    };
    let width = |read: &mut dyn FnMut(usize) -> Option<u32>| {
        let size = read(1)?.checked_sub(u32::from(NUMBER) - 1)?;
        (1..=4).contains(&size).then_some(size as usize)
    };
    let mut array = |limit: u32| -> Option<u32> {
        let size = width(&mut read)?;
        let count = read(size)?;
        if count > MAX_NAME_NODES * 2 {
            return None;
        }
        let size = width(&mut read)?;
        for _ in 0..count {
            // Entries index tables of about this array's size.
            if read(size)? > limit.max(count) + 256 {
                return None;
            }
        }
        Some(count)
    };
    array(0)
        .and_then(&mut array)
        .and_then(&mut array)
        .is_some_and(|names| names > 0)
}

/// The first keystream word is `(seed ^ seed >> 19) ^ t`, with `t` known. The
/// plain body offset normally equals the header length, so the encrypted one
/// gives that word away, and the header Adler-32 confirms the guess.
///
/// Returns `None` for files whose header is not encrypted (v2 among them) and
/// for anything that does not verify.
pub fn find_header_key(bytes: &[u8]) -> Option<u32> {
    if bytes.len() < 8 || &bytes[..4] != b"PSB\0" || !matches!(bytes[4], 3 | 4) || bytes[5] != 0 {
        return None;
    }
    let length = header_bytes(bytes[4])?;
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    if flags & 1 == 0 || flags & !3 != 0 {
        return None;
    }
    let header = bytes.get(..length)?;
    let mut t = StructCrypt::X ^ (StructCrypt::X << 11);
    t ^= t >> 8;
    for plain in [length as u32, 0] {
        let stream = header32(header, 8) ^ plain;
        // The cipher drops the zero high bytes of a word, after which the
        // stream continues with the next word. Try every word length.
        for mask in [u32::MAX, 0x00ff_ffff, 0xffff, 0xff, 0] {
            let mixed = (stream & mask) ^ t;
            // Inverse of `w ^ (w >> 19)`.
            let seed = mixed ^ (mixed >> 19);
            if verifies(header, seed, plain) {
                return Some(seed);
            }
        }
    }
    None
}

fn verifies(encrypted: &[u8], seed: u32, body: u32) -> bool {
    let length = encrypted.len();
    let mut header = [0; 56];
    header[..length].copy_from_slice(encrypted);
    StructCrypt::new(seed).apply(&mut header[8..length]);
    header32(&header, 8) == body && check_header(&header[..length], length).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn first_word(seed: u32) -> u32 {
        let mut t = StructCrypt::X ^ (StructCrypt::X << 11);
        t ^= t >> 8;
        (seed ^ (seed >> 19)) ^ t
    }

    fn encrypted(seed: u32) -> Vec<u8> {
        let mut file = crate::document::tests::sample(3);
        file[8..12].copy_from_slice(&44u32.to_le_bytes());
        let (mut a, mut b) = (1u32, 0u32);
        for &byte in &file[8..40] {
            a += u32::from(byte);
            b += a;
        }
        file[40..44].copy_from_slice(&(((b % 65521) << 16) | (a % 65521)).to_le_bytes());
        file[6] = 1;
        StructCrypt::new(seed).apply(&mut file[8..44]);
        file
    }

    #[test]
    fn recovers_seed() {
        // The last seed makes the first keystream word shorter than four bytes.
        let mut t = StructCrypt::X ^ (StructCrypt::X << 11);
        t ^= t >> 8;
        let short = (t ^ 0x1234) ^ ((t ^ 0x1234) >> 19);
        for seed in [0, 1, 63_176_811, u32::MAX, short] {
            assert_eq!(find_header_key(&encrypted(seed)), Some(seed));
        }
    }

    #[test]
    fn recovers_seed_of_a_v2_body() {
        let plain = crate::document::tests::sample(2);
        assert!(!is_encrypted(&plain));
        let mut short = 1u32;
        while first_word(short) >> 24 != 0 {
            short += 1;
        }
        for seed in [63_176_811, short] {
            let mut file = plain.clone();
            file[8..12].copy_from_slice(&40u32.to_le_bytes());
            let end = header32(&file, 24) as usize;
            StructCrypt::new(seed).apply(&mut file[40..end]);
            assert!(is_encrypted(&file));
            assert_eq!(find_key(&file), Some(seed));
        }
    }

    #[test]
    fn rejects_garbage() {
        assert_eq!(find_header_key(b"PSB\0\x04\0\x01\0"), None);
        assert_eq!(find_header_key(&crate::document::tests::sample(3)), None);
        let mut file = encrypted(7);
        file[20] ^= 1;
        assert_eq!(find_header_key(&file), None);
    }
}
