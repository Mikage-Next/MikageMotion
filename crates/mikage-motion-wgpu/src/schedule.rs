// SPDX-License-Identifier: GPL-3.0-or-later
//! Turns a frame plan into render passes and draws. No GPU work.

use mikage_motion::{Clip, Error, ErrorKind, FramePlan, Mesh, Op, Result};
use mikage_motion::{BLUR_MODE, MOSAIC_MODE};

const MAX_MASKS: usize = 4096;
const MAX_DRAWS: usize = 1 << 16;
/// The layer tree is at most this deep.
const MAX_CHAIN: usize = 256;
const MAX_DEFORMERS: usize = 1 << 16;
/// `MAX_MESH_DIVISIONS` of the plan, which the library does not export.
const MAX_GRID: u32 = 64;

/// A canvas rectangle with exclusive right and bottom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rect {
    pub left: u32,
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
}

impl Rect {
    fn overlaps(&self, other: &Rect) -> bool {
        self.left < other.right
            && other.left < self.right
            && self.top < other.bottom
            && other.top < self.bottom
    }

    fn empty(&self) -> bool {
        self.left >= self.right || self.top >= self.bottom
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Zeroes the stencil bit `bit` over the canvas.
    ClearBit,
    /// Sets the stencil bit `bit` where the mesh covers.
    Mask,
    /// Fixed-function blend mode 0 to 4.
    Color(u8),
    /// Blend mode 256 to 267, which reads the copy of the target.
    Buffered,
    /// One mosaic or blur step: index into the mesh's spatial passes.
    Spatial(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Draw {
    pub kind: Kind,
    /// Unused by `ClearBit`.
    pub mesh: u32,
    /// The stencil bit written by `ClearBit` and `Mask`, else 0.
    pub bit: u8,
    /// The stencil bits tested: those of the clips.
    pub read_mask: u8,
    pub reference: u8,
}

/// One render pass, after copying `copies` from the target.
#[derive(Clone, Debug, Default)]
pub(crate) struct Pass {
    pub copies: Vec<Rect>,
    /// One past its last draw.
    pub end: usize,
}

/// The draw list, reused from frame to frame.
#[derive(Default)]
pub(crate) struct Schedule {
    pub draws: Vec<Draw>,
    passes: Vec<Pass>,
    pass_count: usize,
    /// Whether the last pass's copy can still be shared.
    open: bool,
    members: Vec<Vec<u32>>,
    /// Draws still to come which test each mask.
    uses: Vec<u32>,
    /// 0 unvisited, 1 in progress, 2 done.
    state: Vec<u8>,
    /// Each live mask's stencil bit, else 0.
    bits: Vec<u8>,
    live: u8,
    dirty: u8,
}

fn invalid(message: &'static str) -> Error {
    Error::new(ErrorKind::Argument, message)
}

fn limit(message: &'static str) -> Error {
    Error::new(ErrorKind::Limit, message)
}

/// The clips without repeated masks.
fn unique_clips(clips: &[Clip]) -> impl Iterator<Item = Clip> + '_ {
    clips
        .iter()
        .enumerate()
        .filter(|&(i, c)| !clips[..i].iter().any(|d| d.mask == c.mask))
        .map(|(_, &c)| c)
}

/// Whether one mask is required both ways, so that nothing can pass.
fn contradictory(clips: &[Clip]) -> bool {
    clips
        .iter()
        .any(|a| unique_clips(clips).any(|b| a.mask == b.mask && a.outside != b.outside))
}

/// The canvas pixels a mesh can touch, with a pixel of slack for the GPU's
/// single precision positions.
fn mesh_rect(plan: &FramePlan, mesh: &Mesh) -> Rect {
    let far = f64::INFINITY;
    let mut b = [far, far, -far, -far];
    for v in plan.tessellate(mesh) {
        b = [b[0].min(v.x), b[1].min(v.y), b[2].max(v.x), b[3].max(v.y)];
    }
    // Casts saturate, so a mesh without finite vertices gives an empty rect.
    let clamp = |v: f64, limit: u32| v.clamp(0.0, f64::from(limit)) as u32;
    Rect {
        left: clamp(b[0].floor() - 1.0, plan.width),
        top: clamp(b[1].floor() - 1.0, plan.height),
        right: clamp(b[2].ceil() + 1.0, plan.width),
        bottom: clamp(b[3].ceil() + 1.0, plan.height),
    }
}

/// The capture rectangle of a spatial pass inside the canvas.
pub(crate) fn pass_rect(plan: &FramePlan, mesh: &Mesh, pass: u32) -> Rect {
    let p = &mesh.spatial_passes[pass as usize];
    Rect {
        left: p.left.min(plan.width),
        top: p.top.min(plan.height),
        right: p.right.min(plan.width),
        bottom: p.bottom.min(plan.height),
    }
}

fn check_mesh(plan: &FramePlan, mesh: &Mesh) -> Result<()> {
    let grid = mesh.grid;
    if !(1..=MAX_GRID).contains(&grid.x) || !(1..=MAX_GRID).contains(&grid.y) {
        return Err(invalid("E-mote mesh grid out of range"));
    }
    if mesh.atlas as usize >= plan.atlases.len() {
        return Err(invalid("E-mote mesh atlas out of range"));
    }
    if mesh.chain.len() > MAX_CHAIN {
        return Err(limit("E-mote deformer chain too long"));
    }
    if mesh
        .chain
        .iter()
        .any(|&i| i as usize >= plan.deformers.len())
    {
        return Err(invalid("E-mote mesh deformer out of range"));
    }
    if mesh
        .clips
        .iter()
        .any(|c| c.mask as usize >= plan.mask_count as usize)
    {
        return Err(invalid("E-mote mesh mask out of range"));
    }
    let mode = mesh.blend_mode;
    if mode > 4 && !(256..=BLUR_MODE).contains(&mode) {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "unsupported E-mote pixel blend operation",
        ));
    }
    if mesh.spatial_passes.iter().any(|p| p.blur_kernel > 4) {
        return Err(invalid("E-mote blur kernel out of range"));
    }
    Ok(())
}

impl Schedule {
    pub fn passes(&self) -> &[Pass] {
        &self.passes[..self.pass_count]
    }

    pub fn reads(&self) -> bool {
        self.passes().iter().any(|p| !p.copies.is_empty())
    }

    fn next_pass(&mut self) {
        if let Some(last) = self.pass_count.checked_sub(1) {
            self.passes[last].end = self.draws.len();
        }
        if self.pass_count == self.passes.len() {
            self.passes.push(Pass::default());
        }
        self.passes[self.pass_count].copies.clear();
        self.pass_count += 1;
    }

    fn push(&mut self, draw: Draw) -> Result<()> {
        if self.draws.len() == MAX_DRAWS {
            return Err(limit("E-mote frame has too many draws"));
        }
        self.draws.push(draw);
        Ok(())
    }

    /// Counts the draws which test `mask` and the masks behind it.
    fn count(&mut self, plan: &FramePlan, mask: usize) -> Result<()> {
        self.uses[mask] += 1;
        match self.state[mask] {
            1 => return Err(Error::new(ErrorKind::Invalid, "cyclic E-mote mask")),
            2 => return Ok(()),
            _ => self.state[mask] = 1,
        }
        for i in 0..self.members[mask].len() {
            let mesh = &plan.meshes[self.members[mask][i] as usize];
            for clip in unique_clips(&mesh.clips) {
                self.count(plan, clip.mask as usize)?;
            }
        }
        self.state[mask] = 2;
        Ok(())
    }

    /// The stencil test of a mesh whose masks are live.
    fn test(&self, mesh: &Mesh) -> (u8, u8) {
        let mut read = 0;
        let mut reference = 0;
        for clip in unique_clips(&mesh.clips) {
            let bit = self.bits[clip.mask as usize];
            read |= bit;
            if !clip.outside {
                reference |= bit;
            }
        }
        (read, reference)
    }

    /// Draws `mask` into a free stencil bit unless it is already there.
    fn build(&mut self, plan: &FramePlan, mask: usize) -> Result<()> {
        if self.bits[mask] != 0 {
            return Ok(());
        }
        let free = !self.live;
        if free == 0 {
            return Err(limit("E-mote frame needs more than 8 masks at once"));
        }
        let bit = free & free.wrapping_neg();
        self.live |= bit;
        self.bits[mask] = bit;
        if self.dirty & bit != 0 {
            self.push(Draw {
                kind: Kind::ClearBit,
                mesh: 0,
                bit,
                read_mask: 0,
                reference: 0,
            })?;
        }
        self.dirty |= bit;
        for i in 0..self.members[mask].len() {
            let index = self.members[mask][i];
            let mesh = &plan.meshes[index as usize];
            for clip in unique_clips(&mesh.clips) {
                self.build(plan, clip.mask as usize)?;
            }
            if !contradictory(&mesh.clips) {
                let (read_mask, reference) = self.test(mesh);
                self.push(Draw {
                    kind: Kind::Mask,
                    mesh: index,
                    bit,
                    read_mask,
                    reference: reference | bit,
                })?;
            }
            self.release(mesh);
        }
        Ok(())
    }

    fn release(&mut self, mesh: &Mesh) {
        for clip in unique_clips(&mesh.clips) {
            let mask = clip.mask as usize;
            self.uses[mask] -= 1;
            if self.uses[mask] == 0 {
                self.live &= !self.bits[mask];
                self.bits[mask] = 0;
            }
        }
    }

    /// A draw which needs a copy of `rect` as it is before the draw.
    fn read(&mut self, draw: Draw, rect: Rect) -> Result<()> {
        let shared = self.open
            && !self.passes[self.pass_count - 1]
                .copies
                .iter()
                .any(|r| r.overlaps(&rect));
        if !shared {
            self.next_pass();
            self.open = true;
        }
        self.passes[self.pass_count - 1].copies.push(rect);
        self.push(draw)
    }

    fn color(&mut self, plan: &FramePlan, index: u32) -> Result<()> {
        let mesh = &plan.meshes[index as usize];
        for clip in unique_clips(&mesh.clips) {
            self.build(plan, clip.mask as usize)?;
        }
        if !contradictory(&mesh.clips) {
            let (read_mask, reference) = self.test(mesh);
            let mut draw = Draw {
                kind: Kind::Buffered,
                mesh: index,
                bit: 0,
                read_mask,
                reference,
            };
            match mesh.blend_mode {
                MOSAIC_MODE | BLUR_MODE => {
                    for pass in 0..mesh.spatial_passes.len() as u32 {
                        let rect = pass_rect(plan, mesh, pass);
                        if !rect.empty() {
                            draw.kind = Kind::Spatial(pass);
                            self.read(draw, rect)?;
                        }
                    }
                }
                256.. => {
                    let rect = mesh_rect(plan, mesh);
                    if !rect.empty() {
                        self.read(draw, rect)?;
                    }
                }
                mode => {
                    draw.kind = Kind::Color(mode as u8);
                    self.open = false;
                    self.push(draw)?;
                }
            }
        }
        self.release(mesh);
        Ok(())
    }

    /// Fills the schedule. Masks are drawn right before their first use and
    /// keep their bit until their last one; `plan.ops` only names the members
    /// of each mask and the colour order.
    pub fn build_frame(&mut self, plan: &FramePlan) -> Result<()> {
        let masks = plan.mask_count as usize;
        if masks > MAX_MASKS || plan.ops.len() > MAX_DRAWS || plan.deformers.len() > MAX_DEFORMERS {
            return Err(limit("E-mote draw list too large"));
        }
        self.draws.clear();
        self.pass_count = 0;
        self.open = false;
        self.members.iter_mut().for_each(Vec::clear);
        self.members.resize_with(masks, Vec::new);
        for list in [&mut self.state, &mut self.bits] {
            list.clear();
            list.resize(masks, 0);
        }
        self.uses.clear();
        self.uses.resize(masks, 0);
        self.live = 0;
        self.dirty = 0;
        self.next_pass();

        for op in &plan.ops {
            let (mask, index) = match *op {
                Op::DrawMask { mask, mesh } => (Some(mask as usize), mesh),
                Op::DrawColor { mesh } => (None, mesh),
                Op::ClearMask { .. } | Op::EndMask { .. } => continue,
            };
            let mesh = plan
                .meshes
                .get(index as usize)
                .ok_or_else(|| invalid("E-mote draw mesh out of range"))?;
            check_mesh(plan, mesh)?;
            if let Some(mask) = mask {
                self.members
                    .get_mut(mask)
                    .ok_or_else(|| invalid("E-mote draw mask out of range"))?
                    .push(index);
            }
        }
        let colors = || {
            plan.ops.iter().filter_map(|op| match *op {
                Op::DrawColor { mesh } => Some(mesh),
                _ => None,
            })
        };
        for index in colors() {
            for clip in unique_clips(&plan.meshes[index as usize].clips) {
                self.count(plan, clip.mask as usize)?;
            }
        }
        for index in colors() {
            self.color(plan, index)?;
        }
        let last = self.pass_count - 1;
        self.passes[last].end = self.draws.len();
        Ok(())
    }
}

#[cfg(test)]
#[path = "schedule_tests.rs"]
mod tests;
