// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwraps the `mdf` container, a size-prefixed zlib stream.

use miniz_oxide::inflate::core::{decompress, inflate_flags, DecompressorOxide};
use miniz_oxide::inflate::TINFLStatus;

use crate::error::{Error, Result};

fn over_limit() -> Error {
    Error::limit("MDF exceeds output budget")
}

fn adler(bytes: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for block in bytes.chunks(5552) {
        for &byte in block {
            a += u32::from(byte);
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

pub(crate) fn inflate_mdf(input: &[u8], limit: usize) -> Result<Vec<u8>> {
    if input.len() < 15 {
        return Err(Error::invalid("truncated MDF wrapper"));
    }
    let expected = u32::from_le_bytes([input[4], input[5], input[6], input[7]]) as usize;
    if expected > limit {
        return Err(over_limit());
    }
    let (cmf, flg) = (u32::from(input[8]), u32::from(input[9]));
    if cmf & 15 != 8 || cmf >> 4 > 7 || ((cmf << 8) + flg) % 31 != 0 {
        return Err(Error::invalid("invalid MDF zlib header"));
    }
    if flg & 32 != 0 {
        return Err(Error::unsupported("MDF requires a preset dictionary"));
    }
    let (stream, trailer) = input[10..].split_at(input.len() - 14);

    // The declared size is untrusted, so the output grows as data arrives.
    let mut output = vec![0; expected.min(4096)];
    let mut state = Box::<DecompressorOxide>::default();
    let (mut read, mut written) = (0, 0);
    loop {
        let (status, consumed, produced) = decompress(
            &mut state,
            &stream[read..],
            &mut output,
            written,
            inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF,
        );
        read += consumed;
        written += produced;
        match status {
            TINFLStatus::Done => break,
            TINFLStatus::HasMoreOutput if output.len() < expected => {
                let size = output.len().saturating_mul(2).min(expected);
                output.resize(size, 0);
            }
            TINFLStatus::HasMoreOutput if expected == limit => return Err(over_limit()),
            TINFLStatus::HasMoreOutput => {
                return Err(Error::invalid("MDF exceeds declared size"));
            }
            _ => return Err(Error::invalid("invalid MDF deflate stream")),
        }
    }
    let checksum = u32::from_be_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    output.truncate(written);
    if read != stream.len() || written != expected || checksum != adler(&output) {
        return Err(Error::invalid(
            "MDF length, trailing bytes or Adler-32 mismatch",
        ));
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    fn wrap(data: &[u8], size: u32) -> Vec<u8> {
        let mut file = b"mdf\0".to_vec();
        file.extend(size.to_le_bytes());
        file.extend(miniz_oxide::deflate::compress_to_vec_zlib(data, 6));
        file
    }

    #[test]
    fn round_trip_and_checks() {
        let data: Vec<u8> = (0..100_000u64).map(|i| (i * i % 251) as u8).collect();
        let file = wrap(&data, data.len() as u32);
        assert_eq!(inflate_mdf(&file, 1 << 20).unwrap(), data);
        let kind = |file: &[u8], limit| inflate_mdf(file, limit).unwrap_err().kind();
        assert_eq!(kind(&file, 100), ErrorKind::Limit);
        assert_eq!(kind(&wrap(&data, 500), 1 << 20), ErrorKind::Invalid);
        assert_eq!(kind(&wrap(&data, 100_001), 1 << 20), ErrorKind::Invalid);
        let mut trailing = file.clone();
        trailing.insert(file.len() - 4, 0);
        assert_eq!(kind(&trailing, 1 << 20), ErrorKind::Invalid);
    }
}
