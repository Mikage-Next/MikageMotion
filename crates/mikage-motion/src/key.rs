// SPDX-License-Identifier: GPL-3.0-or-later
//! Recovers the structure filter seed from an encrypted v3/v4 header.

use crate::document::{check_header, header32, header_bytes, StructCrypt};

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
    fn rejects_garbage() {
        assert_eq!(find_header_key(b"PSB\0\x04\0\x01\0"), None);
        assert_eq!(find_header_key(&crate::document::tests::sample(3)), None);
        let mut file = encrypted(7);
        file[20] ^= 1;
        assert_eq!(find_header_key(&file), None);
    }
}
