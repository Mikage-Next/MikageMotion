// SPDX-License-Identifier: GPL-3.0-or-later
//! Per-drawable blend mode and colour gain. Pixels are blended by the renderer.

use crate::error::{Error, Result};
use crate::spatial::BLUR_MODE;

/// Gains use the packed RGBA channel order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BlendStyle {
    pub mode: u32,
    pub grayscale: f64,
    pub gain: [f64; 4],
}

impl Default for BlendStyle {
    fn default() -> Self {
        Self {
            mode: 0,
            grayscale: 0.0,
            gain: [1.0; 4],
        }
    }
}

/// Multiplies a packed frame colour by the player colour (128 is neutral RGB).
pub(crate) fn modulate_frame_color(rgba: u32, player_color: &[f32; 4]) -> u32 {
    let mut result = 0;
    for (i, &channel) in player_color.iter().enumerate() {
        let shift = 24 - 8 * i as u32;
        let frame = (rgba >> shift) & 255;
        let player = channel.clamp(0.0, 255.0) as u32;
        let byte = if i == 3 {
            frame * player / 255
        } else {
            255.min((frame * player) >> 7)
        };
        result |= byte << shift;
    }
    result
}

pub(crate) fn make_blend_style(
    mode: u32,
    frame_color: Option<u32>,
    player_color: &[f32; 4],
    layer_opacity: f64,
) -> Result<BlendStyle> {
    let op = mode & !0x10;
    if op > 4 && !(256..=BLUR_MODE).contains(&op) {
        return Err(Error::unsupported(
            "unsupported E-mote pixel blend operation",
        ));
    }
    if player_color.iter().any(|c| !c.is_finite()) {
        return Err(Error::invalid("non-finite E-mote player color"));
    }
    if !layer_opacity.is_finite() {
        return Err(Error::invalid("non-finite E-mote layer opacity"));
    }
    let mut style = BlendStyle {
        mode: op,
        ..BlendStyle::default()
    };
    let doubled = mode & 0x10 != 0;
    if frame_color.is_none()
        && *player_color == [128.0, 128.0, 128.0, 255.0]
        && layer_opacity == 1.0
    {
        return Ok(style);
    }
    // Frame and player RGB bytes combine with a seven-bit shift. A half-scale
    // colour normalizes the resulting byte and then doubles it.
    let tint = frame_color.unwrap_or(if doubled { 0x8080_80ff } else { 0xffff_ffff });
    let packed = modulate_frame_color(tint, player_color);
    for (i, gain) in style.gain.iter_mut().enumerate() {
        let scale = if doubled && i < 3 { 2.0 } else { 1.0 };
        *gain = scale * f64::from((packed >> (24 - 8 * i as u32)) & 255) / 255.0;
    }
    Ok(style)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_and_half_scale_colours() {
        let neutral = [128.0, 128.0, 128.0, 255.0];
        let style = make_blend_style(16, None, &neutral, 1.0).unwrap();
        assert_eq!((style.mode, style.gain), (0, [1.0; 4]));
        let style = make_blend_style(16, None, &neutral, 0.5).unwrap();
        assert_eq!(
            style.gain,
            [
                2.0 * 128.0 / 255.0,
                2.0 * 128.0 / 255.0,
                2.0 * 128.0 / 255.0,
                1.0
            ]
        );
        assert_eq!(modulate_frame_color(0xff80_40ff, &neutral), 0xff80_40ff);
        assert!(make_blend_style(5, None, &neutral, 1.0).is_err());
    }
}
