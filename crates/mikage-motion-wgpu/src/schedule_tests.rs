// SPDX-License-Identifier: GPL-3.0-or-later
//! Passes, mask bits and copies of small hand made plans.
use std::sync::Arc;

use mikage_motion::{Affine, Bounds, MeshGrid, Model, SpatialPass, Texture};

use super::*;

fn mesh(x: f64, clips: &[(u32, bool)], mode: u32) -> Mesh {
    Mesh {
        atlas: 0,
        left: 0,
        top: 0,
        width: 4,
        height: 4,
        grid: MeshGrid { x: 1, y: 1 },
        transform: Affine {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx: x,
            ty: 0.0,
        },
        bounds: Bounds {
            width: 4.0,
            height: 4.0,
            origin_x: 0.0,
            origin_y: 0.0,
        },
        patch: None,
        chain: Vec::new(),
        offset: [0.0; 2],
        blend_mode: mode,
        gain: [1.0; 4],
        grayscale: 0.0,
        opacity: 1.0,
        clips: clips
            .iter()
            .map(|&(mask, outside)| Clip { mask, outside })
            .collect(),
        spatial_passes: Vec::new(),
        corner_colors: None,
    }
}

/// `members` are (mask, mesh) pairs and `colors` mesh indices.
fn plan(meshes: Vec<Mesh>, members: &[(u32, u32)], colors: &[u32]) -> FramePlan {
    let mut ops: Vec<Op> = members
        .iter()
        .map(|&(mask, mesh)| Op::DrawMask { mask, mesh })
        .collect();
    ops.extend(colors.iter().map(|&mesh| Op::DrawColor { mesh }));
    FramePlan {
        model: Arc::new(Model::default()),
        width: 64,
        height: 64,
        mask_count: 16,
        smoothing: false,
        clear: [0; 4],
        viewport: Affine {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx: 0.0,
            ty: 0.0,
        },
        deformers: Vec::new(),
        atlases: vec![Arc::new(Texture::default())],
        meshes,
        ops,
    }
}

fn schedule(plan: &FramePlan) -> Result<Schedule> {
    let mut schedule = Schedule::default();
    schedule.build_frame(plan)?;
    Ok(schedule)
}

fn summary(s: &Schedule) -> Vec<(Kind, u32, u8, u8, u8)> {
    s.draws
        .iter()
        .map(|d| (d.kind, d.mesh, d.bit, d.read_mask, d.reference))
        .collect()
}

#[test]
fn masks_are_drawn_before_use_and_bits_reused() {
    // Mask 0 clips mesh 2, mask 1 clips mesh 3 from the outside.
    let meshes = vec![
        mesh(0.0, &[], 0),
        mesh(0.0, &[], 0),
        mesh(0.0, &[(0, false)], 0),
        mesh(0.0, &[(1, true)], 0),
    ];
    let s = schedule(&plan(meshes, &[(0, 0), (1, 1)], &[2, 3])).unwrap();
    use Kind::{ClearBit, Color, Mask};
    assert_eq!(
        summary(&s),
        [
            (Mask, 0, 1, 0, 1),
            (Color(0), 2, 0, 1, 1),
            (ClearBit, 0, 1, 0, 0),
            (Mask, 1, 1, 0, 1),
            (Color(0), 3, 0, 1, 0),
        ]
    );
    assert_eq!(s.passes().len(), 1);
}

#[test]
fn nested_masks_hold_two_bits() {
    let meshes = vec![
        mesh(0.0, &[], 0),
        mesh(0.0, &[(0, false)], 0),
        mesh(0.0, &[(1, false)], 0),
        mesh(0.0, &[(0, true)], 0),
    ];
    let s = schedule(&plan(meshes, &[(0, 0), (1, 1)], &[2, 3])).unwrap();
    use Kind::{Color, Mask};
    // Mask 1 takes bit 1, then mask 0 bit 2 for its member. Mask 0 stays for
    // mesh 3.
    assert_eq!(
        summary(&s),
        [
            (Mask, 0, 2, 0, 2),
            (Mask, 1, 1, 2, 3),
            (Color(0), 2, 0, 1, 1),
            (Color(0), 3, 0, 2, 0),
        ]
    );
}

#[test]
fn more_than_eight_live_masks_fail() {
    let build = |count: u32, twice: bool| {
        let mut meshes = vec![mesh(0.0, &[], 0)];
        meshes.extend((0..count).map(|m| mesh(0.0, &[(m, false)], 0)));
        let members: Vec<_> = (0..count).map(|m| (m, 0)).collect();
        let mut colors: Vec<_> = (1..=count).collect();
        if twice {
            colors.extend(1..=count);
        }
        schedule(&plan(meshes, &members, &colors))
    };
    // One after another, any number fits.
    assert!(build(12, false).is_ok());
    assert!(build(8, true).is_ok());
    assert_eq!(build(9, true).err().unwrap().kind(), ErrorKind::Limit);
}

#[test]
fn cycles_and_bad_indices_fail() {
    let meshes = vec![mesh(0.0, &[(0, false)], 0)];
    assert!(schedule(&plan(meshes.clone(), &[(0, 0)], &[0])).is_err());
    assert!(schedule(&plan(meshes.clone(), &[], &[1])).is_err());
    assert!(schedule(&plan(meshes, &[(99, 0)], &[])).is_err());
}

#[test]
fn contradictory_clips_draw_nothing() {
    let meshes = vec![mesh(0.0, &[(0, false), (0, true)], 0)];
    let s = schedule(&plan(meshes, &[], &[0])).unwrap();
    assert!(s.draws.is_empty());
}

#[test]
fn readers_share_a_copy_while_apart() {
    let meshes = vec![
        mesh(0.0, &[], 256),
        mesh(20.0, &[], 260),
        mesh(2.0, &[], 256),
        mesh(40.0, &[], 0),
        mesh(20.0, &[], 256),
    ];
    let s = schedule(&plan(meshes, &[], &[0, 1, 2, 3, 4])).unwrap();
    let copies: Vec<_> = s.passes().iter().map(|p| p.copies.len()).collect();
    // The first pass only clears. Mesh 2 overlaps mesh 0, and mesh 4 comes
    // after a plain draw.
    assert_eq!(copies, [0, 2, 1, 1]);
    assert_eq!(
        s.passes()[1].copies[0],
        Rect {
            left: 0,
            top: 0,
            right: 5,
            bottom: 5
        }
    );
}

#[test]
fn blur_steps_each_take_a_pass() {
    let mut blurred = mesh(0.0, &[], BLUR_MODE);
    let step = SpatialPass {
        right: 8,
        bottom: 8,
        ..SpatialPass::default()
    };
    blurred.spatial_passes = vec![step.clone(), step];
    let s = schedule(&plan(vec![blurred], &[], &[0])).unwrap();
    assert_eq!(s.passes().len(), 3);
    assert_eq!(s.draws[1].kind, Kind::Spatial(1));
    // Without passes a filter draws nothing.
    let s = schedule(&plan(vec![mesh(0.0, &[], MOSAIC_MODE)], &[], &[0])).unwrap();
    assert!(s.draws.is_empty() && s.passes().len() == 1);
}
