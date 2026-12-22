// SPDX-License-Identifier: GPL-3.0-or-later
//! Texture decoding to straight, top-left RGBA8: BC3, BC7 and raw layouts.

use crate::error::{Error, Result};

pub(crate) const MAX_DIMENSION: u32 = 8192;
const MAX_RGBA_BYTES: u64 = 64 * 1024 * 1024;

type Pixel = [u8; 4];

/// Size of the RGBA8 image, within the image budget.
pub(crate) fn rgba_size(width: u32, height: u32) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(Error::invalid("PSB model: empty atlas texture"));
    }
    let bytes = u64::from(width) * u64::from(height);
    if width > MAX_DIMENSION || height > MAX_DIMENSION || bytes * 4 > MAX_RGBA_BYTES {
        return Err(Error::limit("PSB model: image budget exceeded"));
    }
    Ok(bytes as usize * 4)
}

/// Size of a BC3 or BC7 chunk: 16 bytes per 4x4 block.
pub(crate) fn block_size(width: u32, height: u32) -> usize {
    width.div_ceil(4) as usize * height.div_ceil(4) as usize * 16
}

/// Decodes row-major 4x4 blocks and crops the last column and row.
fn decode_blocks(
    width: u32,
    height: u32,
    blocks: &[u8],
    message: &'static str,
    decode: impl Fn(&[u8; 16]) -> [Pixel; 16],
) -> Result<Vec<u8>> {
    let size = rgba_size(width, height)?;
    if blocks.len() != block_size(width, height) {
        return Err(Error::invalid(message));
    }
    let (width, height) = (width as usize, height as usize);
    let mut rgba = vec![0; size];
    let mut source = blocks.chunks_exact(16);
    for top in (0..height).step_by(4) {
        for left in (0..width).step_by(4) {
            let mut block = [0; 16];
            if let Some(data) = source.next() {
                block.copy_from_slice(data);
            }
            let pixels = decode(&block);
            let columns = (width - left).min(4);
            for (y, row) in pixels.chunks_exact(4).take(height - top).enumerate() {
                let at = ((top + y) * width + left) * 4;
                rgba[at..at + columns * 4].copy_from_slice(row[..columns].as_flattened());
            }
        }
    }
    Ok(rgba)
}

pub fn decode_bc3(width: u32, height: u32, blocks: &[u8]) -> Result<Vec<u8>> {
    let message = "PSB model: BC3 chunk length mismatch";
    decode_blocks(width, height, blocks, message, bc3_block)
}

fn rgb565(bits: u16) -> Pixel {
    let bits = u32::from(bits);
    let (r, g, b) = (bits >> 11, (bits >> 5) & 63, bits & 31);
    [
        ((r << 3) | (r >> 2)) as u8,
        ((g << 2) | (g >> 4)) as u8,
        ((b << 3) | (b >> 2)) as u8,
        255,
    ]
}

fn bc3_block(block: &[u8; 16]) -> [Pixel; 16] {
    let mut alpha = [u32::from(block[0]), u32::from(block[1]), 0, 0, 0, 0, 0, 0];
    let [first, second, ..] = alpha;
    if first > second {
        for i in 1..7 {
            alpha[i as usize + 1] = ((7 - i) * first + i * second) / 7;
        }
    } else {
        for i in 1..5 {
            alpha[i as usize + 1] = ((5 - i) * first + i * second) / 5;
        }
        alpha[6] = 0;
        alpha[7] = 255;
    }
    let bits = u128::from_le_bytes(*block);
    let alpha_index = (bits >> 16) as u64;

    // BC3 always has four color entries, regardless of endpoint ordering.
    let mut colors = [
        rgb565((bits >> 64) as u16),
        rgb565((bits >> 80) as u16),
        [0, 0, 0, 255],
        [0, 0, 0, 255],
    ];
    let [first, second, third, fourth] = &mut colors;
    let endpoints = first.iter().zip(second.iter()).take(3);
    for ((&a, &b), (c, d)) in endpoints.zip(third.iter_mut().zip(fourth)) {
        let (a, b) = (u32::from(a), u32::from(b));
        *c = ((2 * a + b) / 3) as u8;
        *d = ((a + 2 * b) / 3) as u8;
    }
    std::array::from_fn(|i| {
        let mut color = colors[(bits >> (96 + 2 * i)) as usize & 3];
        color[3] = alpha[(alpha_index >> (3 * i)) as usize & 7] as u8;
        color
    })
}

#[rustfmt::skip]
mod bc7_tables {
    // Partition and anchor tables of the format. Two subsets use one bit per
    // pixel, three subsets use two.
    pub(super) const PARTITION2: [u16; 64] = [ 0xcccc,0x8888,0xeeee,0xecc8,0xc880,0xfeec,0xfec8,0xec80,0xc800,0xffec,0xfe80,0xe800,0xffe8,0xff00,0xfff0,0xf000,0xf710,0x008e,0x7100,0x08ce,0x008c,0x7310,0x3100,0x8cce,0x088c,0x3110,0x6666,0x366c,0x17e8,0x0ff0,0x718e,0x399c,0xaaaa,0xf0f0,0x5a5a,0x33cc,0x3c3c,0x55aa,0x9696,0xa55a,0x73ce,0x13c8,0x324c,0x3bdc,0x6996,0xc33c,0x9966,0x0660,0x0272,0x04e4,0x4e40,0x2720,0xc936,0x936c,0x39c6,0x639c,0x9336,0x9cc6,0x817e,0xe718,0xccf0,0x0fcc,0x7744,0xee22 ];
    pub(super) const PARTITION3: [u32; 64] = [ 0xaa685050,0x6a5a5040,0x5a5a4200,0x5450a0a8,0xa5a50000,0xa0a05050,0x5555a0a0,0x5a5a5050,0xaa550000,0xaa555500,0xaaaa5500,0x90909090,0x94949494,0xa4a4a4a4,0xa9a59450,0x2a0a4250,0xa5945040,0x0a425054,0xa5a5a500,0x55a0a0a0,0xa8a85454,0x6a6a4040,0xa4a45000,0x1a1a0500,0x0050a4a4,0xaaa59090,0x14696914,0x69691400,0xa08585a0,0xaa821414,0x50a4a450,0x6a5a0200,0xa9a58000,0x5090a0a8,0xa8a09050,0x24242424,0x00aa5500,0x24924924,0x24499224,0x50a50a50,0x500aa550,0xaaaa4444,0x66660000,0xa5a0a5a0,0x50a050a0,0x69286928,0x44aaaa44,0x66666600,0xaa444444,0x54a854a8,0x95809580,0x96969600,0xa85454a8,0x80959580,0xaa141414,0x96960000,0xaaaa1414,0xa05050a0,0xa0a5a5a0,0x96000000,0x40804080,0xa9a8a9a8,0xaaaaaa44,0x2a4a5254 ];
    pub(super) const ANCHOR2: [u8; 64] = [ 15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,2,8,2,2,8,8,15,2,8,2,2,8,8,2,2,15,15,6,8,2,8,15,15,2,8,2,2,2,15,15,6,6,2,6,8,15,15,2,2,15,15,15,15,15,2,2,15 ];
    pub(super) const ANCHOR3A: [u8; 64] = [ 3,3,15,15,8,3,15,15,8,8,6,6,6,5,3,3,3,3,8,15,3,3,6,10,5,8,8,6,8,5,15,15,8,15,3,5,6,10,8,15,15,3,15,5,15,15,15,15,3,15,5,5,5,8,5,10,5,10,8,13,15,12,3,3 ];
    pub(super) const ANCHOR3B: [u8; 64] = [ 15,8,8,3,15,15,3,8,15,15,15,15,15,15,15,8,15,8,15,3,15,8,15,8,3,15,6,10,15,15,10,8,15,3,15,10,10,8,9,10,6,15,8,15,3,6,6,8,15,3,15,15,15,15,15,15,15,15,15,15,3,15,15,8 ];
}

struct Bc7Mode {
    subsets: usize,
    partition_bits: u32,
    rotation_bits: u32,
    selector_bits: u32,
    color_bits: u32,
    alpha_bits: u32,
    /// One p-bit per endpoint.
    endpoint_pbits: bool,
    /// One p-bit per subset.
    shared_pbits: bool,
    index_bits: u32,
    second_index_bits: u32,
}

#[rustfmt::skip]
const BC7_MODES: [Bc7Mode; 8] = {
    #[allow(clippy::too_many_arguments)] // One row of the mode table.
    const fn mode(
        subsets: usize, partition_bits: u32, rotation_bits: u32, selector_bits: u32,
        color_bits: u32, alpha_bits: u32, endpoint_pbits: bool, shared_pbits: bool,
        index_bits: u32, second_index_bits: u32,
    ) -> Bc7Mode {
        Bc7Mode {
            subsets, partition_bits, rotation_bits, selector_bits, color_bits, alpha_bits,
            endpoint_pbits, shared_pbits, index_bits, second_index_bits,
        }
    }
    [
        mode(3, 4, 0, 0, 4, 0, true, false, 3, 0),
        mode(2, 6, 0, 0, 6, 0, false, true, 3, 0),
        mode(3, 6, 0, 0, 5, 0, false, false, 2, 0),
        mode(2, 6, 0, 0, 7, 0, true, false, 2, 0),
        mode(1, 0, 2, 1, 5, 6, false, false, 2, 3),
        mode(1, 0, 2, 0, 7, 8, false, false, 2, 2),
        mode(1, 0, 0, 0, 7, 7, true, false, 4, 0),
        mode(2, 6, 0, 0, 5, 5, true, false, 2, 0),
    ]
};

fn bc7_weights(bits: u32) -> &'static [u32] {
    match bits {
        2 => &[0, 21, 43, 64],
        3 => &[0, 9, 18, 27, 37, 46, 55, 64],
        _ => &[0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64],
    }
}

fn bc7_block(block: &[u8; 16]) -> [Pixel; 16] {
    use bc7_tables::*;

    let mut bits = u128::from_le_bytes(*block);
    let number = block[0].trailing_zeros();
    let Some(mode) = BC7_MODES.get(number as usize) else {
        // A block without a mode bit is transparent black.
        return [[0; 4]; 16];
    };
    bits >>= number + 1;
    let mut take = |count: u32| {
        let value = bits as u32 & ((1 << count) - 1);
        bits >>= count;
        value
    };
    let partition = take(mode.partition_bits) as usize;
    let rotation = take(mode.rotation_bits);
    let selector = take(mode.selector_bits);
    let count = mode.subsets * 2;
    let mut ends = [[0u32; 4]; 6];
    for channel in 0..4 {
        let width = if channel == 3 {
            mode.alpha_bits
        } else {
            mode.color_bits
        };
        for end in &mut ends[..count] {
            end[channel] = take(width);
        }
    }
    let has_pbits = mode.endpoint_pbits || mode.shared_pbits;
    let mut pbits = [0; 6];
    if mode.endpoint_pbits {
        pbits[..count].iter_mut().for_each(|p| *p = take(1));
    } else if mode.shared_pbits {
        for pair in pbits[..count].chunks_exact_mut(2) {
            pair.fill(take(1));
        }
    }
    // Expand to 8 bits by replicating the top bits.
    for (end, pbit) in ends.iter_mut().zip(pbits).take(count) {
        for (channel, value) in end.iter_mut().enumerate() {
            let mut width = if channel == 3 {
                mode.alpha_bits
            } else {
                mode.color_bits
            };
            if width == 0 {
                *value = 255;
                continue;
            }
            if has_pbits {
                *value = (*value << 1) | pbit;
                width += 1;
            }
            *value <<= 8 - width;
            *value |= *value >> width;
        }
    }

    let subset = |pixel: usize| match mode.subsets {
        2 => usize::from((PARTITION2[partition] >> pixel) & 1),
        3 => ((PARTITION3[partition] >> (2 * pixel)) & 3) as usize,
        _ => 0,
    };
    // The first index of each subset drops its top bit.
    let anchor = |pixel: usize| {
        pixel == 0
            || match mode.subsets {
                2 => pixel == usize::from(ANCHOR2[partition]),
                3 => {
                    pixel == usize::from(ANCHOR3A[partition])
                        || pixel == usize::from(ANCHOR3B[partition])
                }
                _ => false,
            }
    };
    let primary: [u32; 16] = std::array::from_fn(|i| take(mode.index_bits - u32::from(anchor(i))));
    let secondary: [u32; 16] = if mode.second_index_bits == 0 {
        primary
    } else {
        std::array::from_fn(|i| take(mode.second_index_bits - u32::from(i == 0)))
    };
    let second_bits = match mode.second_index_bits {
        0 => mode.index_bits,
        n => n,
    };
    let ((color, color_bits), (alpha, alpha_bits)) = if selector == 0 {
        ((primary, mode.index_bits), (secondary, second_bits))
    } else {
        ((secondary, second_bits), (primary, mode.index_bits))
    };

    std::array::from_fn(|i| {
        let s = subset(i);
        let (low, high) = (ends[s * 2], ends[s * 2 + 1]);
        let color_weight = bc7_weights(color_bits)[color[i] as usize];
        let alpha_weight = bc7_weights(alpha_bits)[alpha[i] as usize];
        let mut pixel: Pixel = std::array::from_fn(|channel| {
            let weight = if channel == 3 {
                alpha_weight
            } else {
                color_weight
            };
            ((low[channel] * (64 - weight) + high[channel] * weight + 32) >> 6) as u8
        });
        if rotation != 0 {
            pixel.swap(3, rotation as usize - 1);
        }
        pixel
    })
}

fn decode_bc7(width: u32, height: u32, blocks: &[u8]) -> Result<Vec<u8>> {
    let message = "PSB model: BC7 chunk length mismatch";
    decode_blocks(width, height, blocks, message, bc7_block)
}

#[derive(Clone, Copy)]
enum Packed {
    Rgb565,
    Rgba5551,
    Rgba4444,
}

fn exchange_fields(word: u32, mask: u32, shift: u32) -> u32 {
    let low = word & mask;
    let high = (word >> shift) & mask;
    (word & !(mask | (mask << shift))) | (low << shift) | high
}

fn unorm_byte(value: u32, maximum: u32) -> u8 {
    ((value * 255 + maximum / 2) / maximum) as u8
}

fn packed_pixel(format: Packed, mut word: u32, windows: bool) -> Pixel {
    // The wire-to-upload permutation precedes GL's non-REV packed extraction.
    // In particular, win/nx RGBA5551 input bit 10 supplies the final alpha bit.
    let field = |word: u32, shift: u32, mask: u32| unorm_byte((word >> shift) & mask, mask);
    match format {
        Packed::Rgb565 => {
            if windows {
                word = exchange_fields(word, 31, 11);
            }
            [
                field(word, 11, 31),
                field(word, 5, 63),
                field(word, 0, 31),
                255,
            ]
        }
        Packed::Rgba5551 => {
            if windows {
                word = exchange_fields(word, 31, 10);
            }
            [
                field(word, 11, 31),
                field(word, 6, 31),
                field(word, 1, 31),
                field(word, 0, 1),
            ]
        }
        // 'win' v2 stores D3DFMT_A4R4G4B4: alpha in bits 15..12.
        Packed::Rgba4444 if windows => [
            field(word, 8, 15),
            field(word, 4, 15),
            field(word, 0, 15),
            field(word, 12, 15),
        ],
        Packed::Rgba4444 => [
            field(word, 12, 15),
            field(word, 8, 15),
            field(word, 4, 15),
            field(word, 0, 15),
        ],
    }
}

/// Expands `RL` data: runs of one repeated pixel and of literal pixels.
/// `rgba_size` is the size the picture has as RGBA8.
pub(crate) fn expand_runs(bytes: &[u8], kind: &str, rgba_size: usize) -> Result<Vec<u8>> {
    let (pixel, size) = match kind {
        "L8" | "A8" => (1, rgba_size / 4),
        "RGBA5650" | "RGBA5551" | "RGBA4444" => (2, rgba_size / 2),
        _ => (4, rgba_size),
    };
    let truncated = || Error::invalid("PSB model: truncated RL texture");
    let mut out = Vec::with_capacity(size);
    let mut rest = bytes;
    while let Some((&control, tail)) = rest.split_first() {
        let count = usize::from(control & 0x7f);
        let (length, times) = if control & 0x80 != 0 {
            (pixel, count + 3)
        } else {
            ((count + 1) * pixel, 1)
        };
        let (data, tail) = tail.split_at_checked(length).ok_or_else(truncated)?;
        if length * times > size - out.len() {
            return Err(Error::invalid("PSB model: RL texture is too long"));
        }
        (0..times).for_each(|_| out.extend_from_slice(data));
        rest = tail;
    }
    Ok(out)
}

/// Decodes the full atlas storage rectangle. For uncompressed textures the root
/// PSB `spec` selects the serialized channel layout.
pub fn decode_texture(
    width: u32,
    height: u32,
    kind: &str,
    spec: &str,
    bytes: &[u8],
) -> Result<Vec<u8>> {
    if kind == "DXT5" {
        return decode_bc3(width, height, bytes);
    }
    if kind == "BC7" || kind.starts_with("BC7_") {
        return decode_bc7(width, height, bytes);
    }
    let windows = matches!(spec, "win" | "nx");
    if !windows && !matches!(spec, "common" | "and" | "ios" | "osx" | "ems") {
        return Err(Error::unsupported(
            "PSB model: unsupported raw texture platform",
        ));
    }
    let size = rgba_size(width, height)?;
    let expect = |length: usize, message: &'static str| {
        if bytes.len() == length {
            Ok(())
        } else {
            Err(Error::invalid(message))
        }
    };
    let format = match kind {
        "RGBA8" | "RGBX8" => {
            expect(size, "PSB model: raw RGBA chunk length mismatch")?;
            let mut rgba = bytes.to_vec();
            if windows {
                rgba.chunks_exact_mut(4).for_each(|pixel| pixel.swap(0, 2));
            }
            return Ok(rgba);
        }
        "L8" => {
            expect(size / 4, "PSB model: luminance chunk length mismatch")?;
            return Ok(bytes.iter().flat_map(|&l| [l, l, l, 255]).collect());
        }
        "A8" => {
            expect(size / 4, "PSB model: alpha chunk length mismatch")?;
            return Ok(bytes.iter().flat_map(|&a| [0, 0, 0, a]).collect());
        }
        "RGBA5650" => Packed::Rgb565,
        "RGBA5551" => Packed::Rgba5551,
        "RGBA4444" => Packed::Rgba4444,
        _ => {
            return Err(Error::unsupported("PSB model: unsupported texture format"));
        }
    };
    expect(size / 2, "PSB model: packed texture chunk length mismatch")?;
    Ok(bytes
        .chunks_exact(2)
        .flat_map(|w| {
            let word = u32::from(u16::from_le_bytes([w[0], w[1]]));
            packed_pixel(format, word, windows)
        })
        .collect())
}

/// Half the size with a 2 by 2 box filter; colours are weighted by alpha.
pub(crate) fn halve(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    let (width, height) = (width as usize, height as usize);
    let (columns, rows) = ((width / 2).max(1), (height / 2).max(1));
    let mut out = Vec::with_capacity(columns * rows * 4);
    for y in 0..rows {
        let lines = [y * 2, (y * 2 + 1).min(height - 1)];
        for x in 0..columns {
            let mut sum = [0u32; 4];
            for line in lines {
                for column in [x * 2, (x * 2 + 1).min(width - 1)] {
                    let at = (line * width + column) * 4;
                    let alpha = u32::from(rgba[at + 3]);
                    for k in 0..3 {
                        sum[k] += u32::from(rgba[at + k]) * alpha;
                    }
                    sum[3] += alpha;
                }
            }
            let weight = sum[3].max(1);
            out.extend(sum[..3].iter().map(|c| (c / weight) as u8));
            out.push((sum[3] / 4) as u8);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;

    #[test]
    fn bc3_interpolates_and_crops() {
        // Alpha 255/0 with index 2, color white/black with index 2.
        let block = [255, 0, 2, 0, 0, 0, 0, 0, 0xff, 0xff, 0, 0, 2, 0, 0, 0];
        let rgba = decode_bc3(3, 2, &block).unwrap();
        assert_eq!(rgba.len(), 24);
        assert_eq!(rgba[..8], [170, 170, 170, 218, 255, 255, 255, 255]);
        let error = decode_bc3(5, 4, &block).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Invalid);
    }

    #[test]
    fn bc7_modes() {
        assert_eq!(bc7_block(&[0; 16]), [[0; 4]; 16]);
        // Mode 6, all endpoint and p-bits set.
        let mut block = [0xff; 16];
        block[0] = 0xc0;
        assert_eq!(bc7_block(&block)[0], [255; 4]);
    }

    #[test]
    fn raw_layouts() {
        let red_565 = 0xf800u16.to_le_bytes();
        let decode = |spec| decode_texture(1, 2, "RGBA5650", spec, &[red_565; 2].concat());
        assert_eq!(decode("common").unwrap()[..4], [255, 0, 0, 255]);
        assert_eq!(decode("win").unwrap()[..4], [0, 0, 255, 255]);
        assert_eq!(
            decode_texture(1, 1, "RGBA8", "win", &[1, 2, 3, 4]).unwrap(),
            [3, 2, 1, 4]
        );
        let error = decode_texture(1, 1, "RGBA8", "ps4", &[0; 4]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        let error = decode_texture(8193, 1, "A8", "win", &[]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Limit);
    }

    #[test]
    fn halving_weighs_colours_by_alpha() {
        let pixels = [200, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 100, 0, 0, 255];
        assert_eq!(halve(&pixels, 2, 2), [150, 0, 0, 127]);
        assert_eq!(halve(&pixels, 4, 1).len(), 8);
        assert_eq!(halve(&[1, 2, 3, 255], 1, 1), [1, 2, 3, 255]);
    }

    #[test]
    fn expands_runs() {
        let bytes = [0x81, 1, 2, 3, 4, 0x01, 5, 5, 5, 5, 6, 6, 6, 6];
        let out = expand_runs(&bytes, "RGBA8", 24).unwrap();
        assert_eq!(out[..16], [1, 2, 3, 4].repeat(4));
        assert_eq!(out[16..], [5, 5, 5, 5, 6, 6, 6, 6]);
        assert!(expand_runs(&bytes, "RGBA8", 20).is_err());
        assert!(expand_runs(&bytes[..12], "RGBA8", 24).is_err());
    }
}
