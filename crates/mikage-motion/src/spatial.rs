// SPDX-License-Identifier: GPL-3.0-or-later
//! Mosaic and blur pass preparation. The renderer captures and filters.

use crate::error::{Error, Result};
use crate::plan::SpatialPass;

pub const MOSAIC_MODE: u32 = 268;
pub const BLUR_MODE: u32 = 269;
pub(crate) const MAX_SPATIAL_PASSES: usize = 4096;

pub(crate) fn spatial_mode(mode: u32) -> bool {
    mode == MOSAIC_MODE || mode == BLUR_MODE
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlurKernel {
    /// Capture extent around the sprite, in pixels.
    pub padding: u32,
    pub offsets: [f32; 3],
    /// Centre, then the weight for each side of each symmetric pair.
    pub weights: [f32; 4],
}

// Meant for bilinear capture samples. The digits are those of the reference.
#[allow(clippy::excessive_precision)]
const KERNELS: [BlurKernel; 5] = [
    BlurKernel {
        padding: 1,
        offsets: [0.5, 0.0, 0.0],
        weights: [0.0, 0.5, 0.0, 0.0],
    },
    BlurKernel {
        padding: 2,
        offsets: [1.2, 0.0, 0.0],
        weights: [0.375, 0.3125, 0.0, 0.0],
    },
    BlurKernel {
        padding: 2,
        offsets: [1.28571428571429, 0.0, 0.0],
        weights: [0.32258064516129, 0.338709677419355, 0.0, 0.0],
    },
    BlurKernel {
        padding: 4,
        offsets: [1.38461538461538, 3.23076923076923, 0.0],
        weights: [
            0.227027027027027,
            0.316216216216216,
            0.0702702702702703,
            0.0,
        ],
    },
    BlurKernel {
        padding: 6,
        offsets: [1.42105263157895, 3.31578947368421, 5.21052631578947],
        weights: [
            0.185714285714286,
            0.288701298701299,
            0.103636363636364,
            0.0148051948051948,
        ],
    },
];

pub fn blur_kernel(index: u32) -> Option<&'static BlurKernel> {
    KERNELS.get(index as usize)
}

fn capture(b: [f32; 4], width: u32, height: u32) -> SpatialPass {
    const EPSILON: f32 = 1.0 / 8192.0;
    let bound = |v: f32, limit: u32| v.clamp(0.0, limit as f32) as u32;
    SpatialPass {
        left: bound((b[0] + EPSILON).floor(), width),
        top: bound((b[1] + EPSILON).floor(), height),
        right: bound((b[2] - EPSILON).ceil(), width),
        bottom: bound((b[3] - EPSILON).ceil(), height),
        ..SpatialPass::default()
    }
}

fn append(passes: &mut Vec<SpatialPass>, pass: SpatialPass) -> Result<()> {
    if pass.left >= pass.right || pass.top >= pass.bottom {
        return Ok(());
    }
    if passes.len() == MAX_SPATIAL_PASSES {
        return Err(Error::limit("E-mote spatial pass budget exceeded"));
    }
    passes.push(pass);
    Ok(())
}

/// `bounds` is the sprite's canvas rectangle: left, top, right, bottom.
pub(crate) fn prepare_spatial_passes(
    mode: u32,
    parameter: f32,
    bounds: [f32; 4],
    width: u32,
    height: u32,
) -> Result<Vec<SpatialPass>> {
    if !parameter.is_finite() || bounds.iter().any(|v| !v.is_finite()) {
        return Err(Error::invalid("non-finite E-mote spatial filter"));
    }
    let mut passes = Vec::new();
    if bounds[0] >= bounds[2]
        || bounds[1] >= bounds[3]
        || bounds[2] <= 0.0
        || bounds[3] <= 0.0
        || bounds[0] >= width as f32
        || bounds[1] >= height as f32
    {
        return Ok(passes);
    }
    if mode == MOSAIC_MODE {
        let inside = width.min(height) as f32;
        let cell = if parameter < 0.0 {
            -parameter
        } else {
            (inside / if 1.0 < parameter { parameter } else { 1.0 }).ceil()
        };
        let mut snapped = bounds;
        for i in 0..2 {
            snapped[i] = (bounds[i] / cell).floor() * cell;
            snapped[i + 2] = (bounds[i + 2] / cell).ceil() * cell;
        }
        let overflow = || Error::invalid("E-mote mosaic grid exceeds finite pixel bounds");
        if snapped.iter().any(|v| !v.is_finite()) {
            return Err(overflow());
        }
        let mut pass = capture(snapped, width, height);
        pass.mosaic_cell = cell;
        let phase_offset = |axis: usize, start: u32| {
            let edge = bounds[axis];
            start as f32 - edge - if edge < 0.0 { parameter } else { 0.0 }
        };
        let offsets = [phase_offset(0, pass.left), phase_offset(1, pass.top)];
        if parameter == 0.0 {
            // Dividing by a signed zero picks the high edge of a clamped
            // sampler for +Inf and the low edge for -Inf or NaN.
            let high_edge = |offset: f32| {
                offset != 0.0 && offset.is_sign_negative() == parameter.is_sign_negative()
            };
            pass.mosaic_corner = Some([high_edge(offsets[0]), high_edge(offsets[1])]);
        } else {
            pass.mosaic_phase = [offsets[0] / parameter, offsets[1] / parameter];
            if pass.mosaic_phase.iter().any(|v| !v.is_finite()) {
                return Err(overflow());
            }
        }
        append(&mut passes, pass)?;
        return Ok(passes);
    }

    let radius = width.min(height) as f32 * parameter + 0.5;
    if radius < 1.0 {
        return Ok(passes);
    }
    if radius > (MAX_SPATIAL_PASSES / 2 * 9) as f32 {
        return Err(Error::limit(
            "E-mote blur radius exceeds spatial pass budget",
        ));
    }
    const STEPS: [u32; 5] = [1, 2, 3, 6, 9];
    let mut remaining = radius as u32;
    while remaining != 0 {
        let kernel = STEPS
            .iter()
            .rposition(|&step| step <= remaining)
            .unwrap_or(0);
        let padding = KERNELS[kernel].padding as f32;
        let mut horizontal = capture(
            [
                bounds[0] - padding,
                bounds[1],
                bounds[2] + padding,
                bounds[3],
            ],
            width,
            height,
        );
        horizontal.blur_kernel = kernel as u32;
        append(&mut passes, horizontal)?;
        let mut vertical = capture(
            [
                bounds[0],
                bounds[1] - padding,
                bounds[2],
                bounds[3] + padding,
            ],
            width,
            height,
        );
        vertical.blur_kernel = kernel as u32;
        vertical.vertical = true;
        append(&mut passes, vertical)?;
        remaining -= STEPS[kernel];
    }
    Ok(passes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blur_splits_the_radius_into_kernel_pairs() {
        let bounds = [10.0, 10.0, 20.0, 20.0];
        let passes = prepare_spatial_passes(BLUR_MODE, 0.105, bounds, 100, 100).unwrap();
        // Radius 11 = 9 + 2.
        let kernels: Vec<_> = passes.iter().map(|p| (p.blur_kernel, p.vertical)).collect();
        assert_eq!(kernels, [(4, false), (4, true), (1, false), (1, true)]);
        assert_eq!(
            (passes[0].left, passes[0].top, passes[0].right),
            (4, 10, 26)
        );
    }

    #[test]
    fn zero_mosaic_collapses_to_a_corner() {
        let bounds = [-3.5, 2.5, 20.0, 20.0];
        let passes = prepare_spatial_passes(MOSAIC_MODE, 0.0, bounds, 100, 100).unwrap();
        assert_eq!(passes.len(), 1);
        assert!(passes[0].mosaic_corner.is_some());
    }
}
