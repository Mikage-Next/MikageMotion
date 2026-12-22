// SPDX-License-Identifier: GPL-3.0-or-later
//! Shader translation, and pixels on a real or software adapter. The GPU
//! tests pass without one.

use std::future::Future;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

use mikage_motion::{Affine, Bounds, Clip, Mesh, Op, SpatialPass, Texture};

use super::*;
use crate::pipelines::SHADER;

#[test]
fn handles_move_between_threads() {
    fn check<T: Send + Sync>() {}
    check::<Uploader>();
    check::<Renderer>();
}

#[test]
fn shader_translates_to_metal_2_4() {
    use naga::back::msl;
    let module = naga::front::wgsl::parse_str(SHADER).unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
    let options = msl::Options {
        lang_version: (2, 4),
        fake_missing_bindings: true,
        ..Default::default()
    };
    let (_, translation) =
        msl::write_string(&module, &info, &options, &Default::default()).unwrap();
    assert_eq!(
        translation.entry_point_names.len(),
        module.entry_points.len()
    );
    for (entry, name) in module
        .entry_points
        .iter()
        .zip(translation.entry_point_names)
    {
        assert!(name.is_ok(), "{}: {name:?}", entry.name);
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
            return value;
        }
        std::thread::yield_now();
    }
}

fn renderer() -> Option<Renderer> {
    let instance = wgpu::Instance::default();
    let adapter = block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, queue) = block_on(adapter.request_device(&Default::default())).ok()?;
    Renderer::new(device, queue, wgpu::TextureFormat::Rgba8Unorm).ok()
}

fn solid(rgba: [u8; 4]) -> Arc<Texture> {
    Arc::new(Texture {
        width: 4,
        height: 4,
        rgba: rgba.repeat(16),
        ..Texture::default()
    })
}

/// A rectangle of `atlas` from (`x`, `y`), `size` wide and tall.
fn quad(atlas: u32, x: f64, y: f64, size: f64) -> Mesh {
    Mesh {
        atlas,
        left: 0,
        top: 0,
        width: 4,
        height: 4,
        grid: MeshGrid { x: 3, y: 2 },
        transform: Affine {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx: x,
            ty: y,
        },
        bounds: Bounds {
            width: size,
            height: size,
            origin_x: 0.0,
            origin_y: 0.0,
        },
        patch: None,
        chain: Vec::new(),
        offset: [0.0; 2],
        blend_mode: 0,
        gain: [1.0; 4],
        grayscale: 0.0,
        opacity: 1.0,
        clips: Vec::new(),
        spatial_passes: Vec::new(),
        corner_colors: None,
    }
}

fn plan(atlases: Vec<Arc<Texture>>, meshes: Vec<Mesh>, members: &[(u32, u32)]) -> FramePlan {
    let mut ops: Vec<Op> = members
        .iter()
        .map(|&(mask, mesh)| Op::DrawMask { mask, mesh })
        .collect();
    ops.extend(
        (0..meshes.len() as u32)
            .filter(|m| !members.iter().any(|x| x.1 == *m))
            .map(|mesh| Op::DrawColor { mesh }),
    );
    FramePlan {
        model: Default::default(),
        width: 32,
        height: 32,
        mask_count: 32,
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
        atlases,
        meshes,
        ops,
    }
}

fn pixel(image: &[u8], x: usize, y: usize) -> [u8; 4] {
    let at = (y * 32 + x) * 4;
    [image[at], image[at + 1], image[at + 2], image[at + 3]]
}

fn close(found: [u8; 4], expected: [u8; 4]) {
    assert!(
        found.iter().zip(expected).all(|(&a, b)| a.abs_diff(b) <= 1),
        "{found:?} != {expected:?}"
    );
}

#[test]
fn blend_modes_into_a_premultiplied_target() {
    let Some(mut renderer) = renderer() else {
        return;
    };
    let below = solid([100, 150, 200, 255]);
    let above = solid([200, 100, 40, 128]);
    // Computed from the blend formulas for these two colours.
    let cases: [(u32, [u8; 4]); 17] = [
        (0, [150, 125, 120, 255]),
        (1, [200, 200, 220, 255]),
        (2, [0, 100, 180, 255]),
        (3, [89, 104, 115, 255]),
        (4, [161, 171, 204, 255]),
        (256, [178, 200, 220, 255]),
        (257, [72, 75, 100, 255]),
        (258, [129, 139, 181, 255]),
        (259, [144, 134, 131, 255]),
        (260, [120, 142, 185, 255]),
        (261, [178, 199, 219, 255]),
        (262, [79, 75, 100, 255]),
        (263, [150, 150, 200, 255]),
        (264, [100, 125, 120, 255]),
        (265, [100, 100, 180, 255]),
        (266, [122, 141, 189, 255]),
        (267, [105, 102, 111, 255]),
    ];
    for (mode, expected) in cases {
        let mut top = quad(1, 0.0, 0.0, 32.0);
        top.blend_mode = mode;
        let plan = plan(
            vec![below.clone(), above.clone()],
            vec![quad(0, 0.0, 0.0, 32.0), top],
            &[],
        );
        let image = renderer.render_image(&plan).unwrap();
        let found = pixel(&image, 10, 20);
        assert!(
            found.iter().zip(expected).all(|(&a, b)| a.abs_diff(b) <= 2),
            "mode {mode}: {found:?} != {expected:?}"
        );
        assert_eq!(renderer.stats().passes, 1 + u32::from(mode >= 256));
    }
}

#[test]
fn nested_and_outside_clips() {
    let Some(mut renderer) = renderer() else {
        return;
    };
    // Mask 0 covers the left half; mask 1 the top half, itself clipped to
    // mask 0. Mesh 2 draws outside mask 1.
    let mut top = quad(0, 0.0, -16.0, 32.0);
    top.clips = vec![Clip {
        mask: 0,
        outside: false,
    }];
    let mut color = quad(0, 0.0, 0.0, 32.0);
    color.clips = vec![Clip {
        mask: 1,
        outside: true,
    }];
    let meshes = vec![quad(0, -16.0, 0.0, 32.0), top, color];
    let plan = plan(vec![solid([255; 4])], meshes, &[(0, 0), (1, 1)]);
    let image = renderer.render_image(&plan).unwrap();
    close(pixel(&image, 8, 8), [0; 4]);
    close(pixel(&image, 24, 8), [255; 4]);
    close(pixel(&image, 8, 24), [255; 4]);
    close(pixel(&image, 24, 24), [255; 4]);
}

#[test]
fn a_reused_stencil_bit_is_cleared() {
    let Some(mut renderer) = renderer() else {
        return;
    };
    // Twenty masks in turn, each covering its own column.
    let mut meshes: Vec<Mesh> = (0..20)
        .map(|i| quad(0, f64::from(i) - 31.0, 0.0, 32.0))
        .collect();
    let members: Vec<_> = (0..20).map(|i| (i, i)).collect();
    for i in 0..20 {
        let mut color = quad(0, 0.0, 0.0, 32.0);
        color.clips = vec![Clip {
            mask: i,
            outside: false,
        }];
        meshes.push(color);
    }
    // Only the last mask reaches past column 1.
    meshes[19] = quad(0, -12.0, 0.0, 32.0);
    let mut plan = plan(vec![solid([0, 0, 255, 255])], meshes, &members);
    plan.ops.truncate(20);
    plan.ops.push(Op::DrawColor { mesh: 39 });
    plan.ops.push(Op::DrawColor { mesh: 20 });
    let image = renderer.render_image(&plan).unwrap();
    close(pixel(&image, 19, 3), [0, 0, 255, 255]);
    close(pixel(&image, 20, 3), [0; 4]);
    assert_eq!(renderer.stats().passes, 1);
}

#[test]
fn corner_colours_and_opacity() {
    let Some(mut renderer) = renderer() else {
        return;
    };
    let mut mesh = quad(0, 0.0, 0.0, 32.0);
    mesh.grid = MeshGrid { x: 1, y: 1 };
    mesh.corner_colors = Some([0xff00_00ff, 0x00ff_00ff, 0xff00_00ff, 0x00ff_00ff]);
    mesh.opacity = 0.5;
    let image = renderer
        .render_image(&plan(vec![solid([255; 4])], vec![mesh], &[]))
        .unwrap();
    // The right corner has weight 1 only at the far edge.
    let found = pixel(&image, 15, 15);
    close(found, [66, 62, 0, 128]);
}

#[test]
fn mosaic_and_blur_read_the_picture() {
    let Some(mut renderer) = renderer() else {
        return;
    };
    let white = quad(0, 0.0, 0.0, 16.0);
    let mut black = quad(1, 16.0, 0.0, 16.0);
    black.bounds.height = 32.0;
    let atlases = vec![solid([255; 4]), solid([0, 0, 0, 255])];
    let filter = |mode, pass: SpatialPass| {
        let mut mesh = quad(0, 0.0, 0.0, 32.0);
        mesh.blend_mode = mode;
        mesh.spatial_passes = vec![pass];
        mesh
    };
    let whole = SpatialPass {
        right: 32,
        bottom: 32,
        ..SpatialPass::default()
    };
    // Kernel 0 averages the neighbours half a pixel away on both sides.
    let blur = filter(mikage_motion::BLUR_MODE, whole.clone());
    let meshes = vec![white.clone(), black.clone(), blur];
    let image = renderer
        .render_image(&plan(atlases.clone(), meshes, &[]))
        .unwrap();
    close(pixel(&image, 8, 8), [255; 4]);
    close(pixel(&image, 15, 8), [191, 191, 191, 255]);
    close(pixel(&image, 16, 8), [64, 64, 64, 255]);
    assert_eq!(renderer.stats().passes, 2);
    // Cells of 32 pixels read the sample at the cell's far edge.
    let mosaic = filter(
        mikage_motion::MOSAIC_MODE,
        SpatialPass {
            mosaic_cell: 32.0,
            ..whole
        },
    );
    let image = renderer
        .render_image(&plan(atlases, vec![white, black, mosaic], &[]))
        .unwrap();
    close(pixel(&image, 8, 8), [0, 0, 0, 255]);
    close(pixel(&image, 24, 24), [0, 0, 0, 255]);
}

#[test]
fn a_cropped_plan_draws_the_same_pixels() {
    let Some(mut renderer) = renderer() else {
        return;
    };
    let mut filtered = quad(1, 9.0, 13.0, 20.0);
    filtered.blend_mode = mikage_motion::MOSAIC_MODE;
    filtered.spatial_passes = vec![SpatialPass {
        left: 8,
        top: 8,
        right: 32,
        bottom: 40,
        mosaic_cell: 8.0,
        mosaic_phase: [-0.125, -0.625],
        ..SpatialPass::default()
    }];
    let atlases = vec![solid([255, 0, 0, 255]), solid([0, 0, 255, 200])];
    let meshes = vec![quad(0, 12.0, 10.0, 17.0), filtered];
    let mut plan = plan(atlases, meshes, &[]);
    plan.width = 64;
    plan.height = 64;
    let bounds = plan.content_bounds().unwrap();
    assert!(bounds[0] <= 8.0 && bounds[1] <= 8.0 && bounds[2] >= 32.0 && bounds[3] >= 40.0);
    let full = renderer.render_image(&plan).unwrap();
    assert!(!plan.is_blank());
    plan.crop(5, 7, 40, 36);
    let part = renderer.render_image(&plan).unwrap();
    assert!(part.iter().any(|&b| b != 0));
    for y in 0..36 {
        for x in 0..40 {
            assert_eq!(
                part[(y * 40 + x) * 4..][..4],
                full[((y + 7) * 64 + x + 5) * 4..][..4]
            );
        }
    }
}
