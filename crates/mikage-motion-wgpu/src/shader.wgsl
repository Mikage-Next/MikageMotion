// SPDX-License-Identifier: GPL-3.0-or-later
// The vertex stage bends the sprites. The fragment stages follow the colour
// rules of the software compositor, with a premultiplied target.

struct Globals {
    // Canvas width and height.
    canvas: vec4<f32>,
    // Model space to canvas pixels: a, b, c, d, then tx, ty.
    view: vec4<f32>,
    shift: vec4<f32>,
};

// One draw of one mesh.
struct Record {
    linear: vec4<f32>,
    // Translation, then the offset added after the chain.
    translate: vec4<f32>,
    // Width, height, origin.
    bounds: vec4<f32>,
    // Atlas rectangle in texture coordinates: start, size.
    atlas: vec4<f32>,
    // RGB gain, then alpha gain times opacity.
    gain: vec4<f32>,
    // Grayscale, mosaic cell size, mosaic phase.
    params: vec4<f32>,
    corners: vec4<u32>,
    // Grid x, grid y, patch index, flags.
    grid: vec4<u32>,
    // Chain start, chain length, blend mode.
    chain: vec4<u32>,
    // Capture rectangle of a spatial pass.
    rect: vec4<u32>,
    offsets: vec4<f32>,
    weights: vec4<f32>,
};

// A bent parent. `inverse` and `origin` take a model space point relative to
// `rest` to the patch parameters. Control points are relative to `base`.
struct Deformer {
    inverse: vec4<f32>,
    rest: vec2<f32>,
    origin: vec2<f32>,
    base: vec2<f32>,
    unused: vec2<f32>,
    points: array<vec2<f32>, 16>,
};

const NO_PATCH: u32 = 0xffffffffu;
const HAS_CORNERS: u32 = 1u;
const VERTICAL: u32 = 2u;
const MOSAIC_CORNER: u32 = 4u;
const CORNER_HIGH_X: u32 = 8u;
const CORNER_HIGH_Y: u32 = 16u;
const LUMA: vec3<f32> = vec3<f32>(0.298912, 0.586611, 0.114478);

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<storage, read> records: array<Record>;
@group(0) @binding(2) var<storage, read> deformers: array<Deformer>;
@group(0) @binding(3) var<storage, read> patches: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> chains: array<u32>;

@group(1) @binding(0) var atlas_texture: texture_2d<f32>;
@group(1) @binding(1) var atlas_sampler: sampler;

// A copy of the target, for the draws which read the picture below.
@group(2) @binding(0) var below: texture_2d<f32>;

struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) params: vec4<f32>,
    // Blend mode and flags.
    @location(3) @interpolate(flat) mode: vec2<u32>,
    @location(4) @interpolate(flat) rect: vec4<u32>,
    @location(5) @interpolate(flat) offsets: vec4<f32>,
    @location(6) @interpolate(flat) weights: vec4<f32>,
};

fn bernstein(t: f32) -> vec4<f32> {
    let s = 1.0 - t;
    return vec4<f32>(s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t);
}

fn warp(index: u32, point: vec2<f32>) -> vec2<f32> {
    let q = point - deformers[index].rest;
    let m = deformers[index].inverse;
    let uv = vec2<f32>(m.x * q.x + m.y * q.y, m.z * q.x + m.w * q.y) + deformers[index].origin;
    var horizontal = bernstein(uv.x);
    var vertical = bernstein(uv.y);
    var sum = vec2<f32>(0.0);
    for (var row = 0u; row < 4u; row++) {
        for (var col = 0u; col < 4u; col++) {
            sum += vertical[row] * horizontal[col] * deformers[index].points[row * 4u + col];
        }
    }
    return deformers[index].base + sum;
}

// Canvas pixels of one grid point.
fn mesh_position(index: u32, grid_uv: vec2<f32>) -> vec2<f32> {
    let r = records[index];
    var uv = grid_uv;
    if (r.grid.z != NO_PATCH) {
        var horizontal = bernstein(grid_uv.x);
        var vertical = bernstein(grid_uv.y);
        var sum = vec2<f32>(0.0);
        for (var row = 0u; row < 4u; row++) {
            for (var col = 0u; col < 4u; col++) {
                sum += vertical[row] * horizontal[col] * patches[r.grid.z * 16u + row * 4u + col];
            }
        }
        uv = sum;
    }
    let local = uv * r.bounds.xy - r.bounds.zw;
    var point = vec2<f32>(
        r.translate.x + r.linear.x * local.x + r.linear.z * local.y,
        r.translate.y + r.linear.y * local.x + r.linear.w * local.y,
    );
    for (var i = 0u; i < r.chain.y; i++) {
        point = warp(chains[r.chain.x + i], point);
    }
    point += r.translate.zw;
    return vec2<f32>(
        globals.shift.x + globals.view.x * point.x + globals.view.z * point.y,
        globals.shift.y + globals.view.y * point.x + globals.view.w * point.y,
    );
}

// Two channels per word with an 8-bit weight, as the native colour grid.
fn mix_lanes(first: u32, last: u32, weight: u32) -> u32 {
    let a = (256u - weight) * (first & 0xff00ffu);
    return ((a + weight * (last & 0xff00ffu)) >> 8u) & 0xff00ffu;
}

fn mix_color(first: u32, last: u32, weight: u32) -> u32 {
    return mix_lanes(first, last, weight) | (mix_lanes(first >> 8u, last >> 8u, weight) << 8u);
}

fn corner_color(corners: vec4<u32>, grid: vec2<u32>, at: vec2<u32>) -> vec4<f32> {
    let wy = 256u * at.y / grid.y;
    let left = mix_color(corners.x, corners.z, wy);
    let right = mix_color(corners.y, corners.w, wy);
    let c = mix_color(left, right, 256u * at.x / grid.x);
    let bytes = vec4<u32>(c >> 24u, (c >> 16u) & 255u, (c >> 8u) & 255u, c & 255u);
    return vec4<f32>(bytes) / 255.0;
}

@vertex
fn vs_mesh(@builtin(vertex_index) vertex: u32, @builtin(instance_index) index: u32) -> Varyings {
    let r = records[index];
    let columns = r.grid.x + 1u;
    let at = vec2<u32>(vertex % columns, vertex / columns);
    let uv = vec2<f32>(at) / vec2<f32>(r.grid.xy);
    let canvas = mesh_position(index, uv);
    var out: Varyings;
    out.position = vec4<f32>(
        canvas.x / globals.canvas.x * 2.0 - 1.0,
        1.0 - canvas.y / globals.canvas.y * 2.0,
        0.0,
        1.0,
    );
    out.uv = r.atlas.xy + uv * r.atlas.zw;
    out.color = r.gain;
    if ((r.grid.w & HAS_CORNERS) != 0u) {
        out.color *= corner_color(r.corners, r.grid.xy, at);
    }
    out.params = r.params;
    out.mode = vec2<u32>(r.chain.z, r.grid.w);
    out.rect = r.rect;
    out.offsets = r.offsets;
    out.weights = r.weights;
    return out;
}

fn texel(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(atlas_texture, atlas_sampler, uv, 0.0);
}

// Straight colour with grayscale and gain, and the coverage alpha.
fn shade(v: Varyings) -> vec4<f32> {
    let t = texel(v.uv);
    let gray = dot(t.rgb, LUMA);
    let sampled = t.rgb + (vec3<f32>(gray) - t.rgb) * v.params.x;
    let rgb = clamp(sampled * v.color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(rgb, clamp(t.a * v.color.a, 0.0, 1.0));
}

// Modes 0, 1 and 2 multiply by alpha in the blend unit.
@fragment
fn fs_straight(v: Varyings) -> @location(0) vec4<f32> {
    let c = shade(v);
    if (c.a <= 0.003) {
        discard;
    }
    return c;
}

// Modes 3 and 4 take premultiplied colour.
@fragment
fn fs_premultiplied(v: Varyings) -> @location(0) vec4<f32> {
    let c = shade(v);
    if (c.a <= 0.003) {
        discard;
    }
    return vec4<f32>(c.rgb * c.a, c.a);
}

// Only the stencil is written; the colour target is masked off.
@fragment
fn fs_mask(v: Varyings) -> @location(0) vec4<f32> {
    if (clamp(texel(v.uv).a * v.color.a, 0.0, 1.0) <= 0.003) {
        discard;
    }
    return vec4<f32>(0.0);
}

// The blends 256 to 267, numbered from 0.
fn combine(mode: u32, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    let one = vec3<f32>(1.0);
    let tiny = vec3<f32>(1e-6);
    var r = b;
    switch mode {
        case 0u: { r = b + c; }
        case 1u: { r = b + c - one; }
        case 2u: { r = select(one - (one - b) * (one - c) * 2.0, b * c * 2.0, b < vec3<f32>(0.5)); }
        case 3u: { r = select(one - (one - b) * (one - c) * 2.0, b * c * 2.0, c < vec3<f32>(0.5)); }
        case 4u: {
            let e = select((one - c) * 2.0, vec3<f32>(0.5) / max(c, tiny), c > vec3<f32>(0.5));
            r = select(pow(max(b, tiny), e), vec3<f32>(0.0), (b <= vec3<f32>(0.0)) & (e > vec3<f32>(0.0)));
        }
        case 5u: { r = b / max(one - c, tiny); }
        case 6u: { r = one - (one - b) / max(c, tiny); }
        case 7u: { r = max(b, c); }
        case 8u: { r = min(b, c); }
        case 9u: { r = abs(b - c); }
        case 10u: { r = b + c - 2.0 * b * c; }
        case 11u: { r = dot(b, LUMA) * c; }
        default: {}
    }
    return clamp(r, vec3<f32>(0.0), one);
}

fn straight(p: vec4<f32>) -> vec3<f32> {
    if (p.a <= 0.0) {
        return vec3<f32>(0.0);
    }
    return min(p.rgb / p.a, vec3<f32>(1.0));
}

@fragment
fn fs_buffered(v: Varyings) -> @location(0) vec4<f32> {
    let c = shade(v);
    if (c.a <= 0.003) {
        discard;
    }
    let d = textureLoad(below, vec2<i32>(v.position.xy), 0);
    if (d.a <= 0.0) {
        return d;
    }
    let r = combine(v.mode.x - 256u, d.rgb / d.a, c.rgb) * d.a;
    return vec4<f32>(mix(d.rgb, r, c.a), d.a);
}

// Mosaic and blur sample the capture rectangle of the copy. Positions are in
// capture pixels, top row first.
fn captured(rect: vec4<u32>, col: u32, row: u32) -> vec3<f32> {
    return straight(textureLoad(below, vec2<i32>(rect.xy + vec2<u32>(col, row)), 0));
}

// Nearest sample. Rows are picked in bottom-up texture order, which decides
// exact texel edges.
fn nearest(rect: vec4<u32>, p: vec2<f32>) -> vec3<f32> {
    let size = rect.zw - rect.xy;
    let col = u32(clamp(p.x, 0.0, f32(size.x - 1u)));
    let row = size.y - 1u - u32(clamp(f32(size.y) - p.y, 0.0, f32(size.y - 1u)));
    return captured(rect, col, row);
}

fn bilinear(rect: vec4<u32>, p: vec2<f32>) -> vec3<f32> {
    let size = rect.zw - rect.xy;
    let q = clamp(p - vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(size - vec2<u32>(1u)));
    let first = vec2<u32>(q);
    let last = min(size - vec2<u32>(1u), first + vec2<u32>(1u));
    let f = q - vec2<f32>(first);
    let top = captured(rect, first.x, first.y) * (1.0 - f.x) + captured(rect, last.x, first.y) * f.x;
    let bottom = captured(rect, first.x, last.y) * (1.0 - f.x) + captured(rect, last.x, last.y) * f.x;
    return top * (1.0 - f.y) + bottom * f.y;
}

@fragment
fn fs_spatial(v: Varyings) -> @location(0) vec4<f32> {
    let alpha = clamp(texel(v.uv).a * v.color.a, 0.0, 1.0);
    let pixel = vec2<u32>(v.position.xy);
    if (alpha <= 0.0 || any(pixel < v.rect.xy) || any(pixel >= v.rect.zw)) {
        discard;
    }
    let size = vec2<f32>(v.rect.zw - v.rect.xy);
    let p = vec2<f32>(pixel - v.rect.xy) + vec2<f32>(0.5);
    let d = textureLoad(below, vec2<i32>(pixel), 0);
    let center = straight(d);
    let cell = v.params.y;
    var filtered = vec3<f32>(0.0);
    if ((v.mode.y & MOSAIC_CORNER) != 0u) {
        let x = select(0.5, size.x - 0.5, (v.mode.y & CORNER_HIGH_X) != 0u);
        let y = select(size.y - 0.5, 0.5, (v.mode.y & CORNER_HIGH_Y) != 0u);
        filtered = nearest(v.rect, vec2<f32>(x, y));
    } else if (cell != 0.0) {
        let qx = ceil(p.x / cell) * cell + v.params.z;
        let qy = ceil((size.y - p.y) / cell) * cell + v.params.w;
        filtered = nearest(v.rect, vec2<f32>(qx, size.y - qy));
    } else {
        var offsets = v.offsets;
        var weights = v.weights;
        filtered = center * weights.x;
        for (var t = 0u; t < 3u; t++) {
            let weight = weights[t + 1u];
            if (weight == 0.0) {
                break;
            }
            var delta = vec2<f32>(offsets[t], 0.0);
            if ((v.mode.y & VERTICAL) != 0u) {
                delta = vec2<f32>(0.0, offsets[t]);
            }
            filtered += bilinear(v.rect, p + vec2<f32>(delta.x, -delta.y)) * weight;
            filtered += bilinear(v.rect, p + vec2<f32>(-delta.x, delta.y)) * weight;
        }
    }
    let mixed = clamp(center * (1.0 - alpha) + filtered * alpha, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(mixed * d.a, d.a);
}

// One triangle over the whole canvas, to clear a stencil bit.
@vertex
fn vs_clear(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vertex << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vertex & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_clear() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0);
}
