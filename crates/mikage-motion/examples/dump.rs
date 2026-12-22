// SPDX-License-Identifier: GPL-3.0-or-later
//! Plays a timeline, dumps the variables and triangles, and times the player.
//!
//! `dump <psb> <key|-> <timeline> <ticks> <outprefix>`

use std::collections::BTreeSet;
use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::Arc;
use std::time::Instant;

use mikage_motion::{Model, Op, ParseOptions, PlayFlags, Player};

const WIDTH: u32 = 2000;
const HEIGHT: u32 = 2600;
const TIMED_TICKS: usize = 200;

fn parse_key(text: &str) -> Result<Option<u32>, std::num::ParseIntError> {
    if text == "-" {
        return Ok(None);
    }
    match text.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16).map(Some),
        None => text.parse().map(Some),
    }
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, path, key, timeline, ticks, prefix] = args.as_slice() else {
        return Err("usage: dump <psb> <key|-> <timeline> <ticks> <outprefix>".into());
    };
    let bytes = std::fs::read(path)?;
    let ticks: usize = ticks.parse()?;

    let start = Instant::now();
    let mut options = ParseOptions {
        key: parse_key(key)?,
        accept_mdf: true,
        ..ParseOptions::default()
    };
    let model = Arc::new(Model::load(&bytes, &mut options)?);
    let mut player = Player::new(model)?;
    let load = start.elapsed();

    player.set_blink_enabled(false);
    player.set_scale(1.0, 0.0, 0.0)?;
    player.set_coord(0.0, 0.0, 0.0, 0.0)?;
    player.play_timeline(timeline, PlayFlags::default())?;
    for _ in 0..ticks {
        player.progress(1.0)?;
    }

    let mut out = BufWriter::new(File::create(format!("{prefix}.var"))?);
    for index in 0..player.variable_count() {
        let label = player.variable_label(index).unwrap_or_default();
        writeln!(out, "{label} {}", player.variable(label))?;
    }
    out.flush()?;

    let plan = player.frame_plan(WIDTH, HEIGHT)?;
    let mut out = BufWriter::new(File::create(format!("{prefix}.txt"))?);
    let (mut draws, mut count, mut modes) = (0, 0, BTreeSet::new());
    for op in &plan.ops {
        let Op::DrawColor { mesh } = *op else {
            continue;
        };
        let mesh = &plan.meshes[mesh as usize];
        modes.insert(mesh.blend_mode);
        draws += 1;
        let (gx, gy) = (mesh.grid.x as usize, mesh.grid.y as usize);
        writeln!(
            out,
            "D {} {} {} {:?}",
            mesh.atlas,
            mesh.opacity * mesh.gain[3],
            gx * gy * 6,
            mesh.clips
        )?;
        let vertices = plan.tessellate(mesh);
        for y in 0..gy {
            for x in 0..gx {
                for (i, j) in [(0, 0), (1, 0), (0, 1), (1, 0), (1, 1), (0, 1)] {
                    let v = vertices[(y + j) * (gx + 1) + x + i];
                    writeln!(
                        out,
                        "{} {} {} {}",
                        v.x - f64::from(WIDTH) / 2.0,
                        v.y - f64::from(HEIGHT) / 2.0,
                        f64::from(mesh.left) + v.u * f64::from(mesh.width),
                        f64::from(mesh.top) + v.v * f64::from(mesh.height)
                    )?;
                    count += 1;
                }
            }
        }
    }
    out.flush()?;

    let (mut tick, mut total) = (Vec::new(), Vec::new());
    for _ in 0..TIMED_TICKS {
        let start = Instant::now();
        player.progress(1.0)?;
        tick.push(start.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(player.frame_plan(WIDTH, HEIGHT)?);
        total.push(start.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "mikage {timeline} load_ms {:.1} tick_ms {:.3} tick+plan_ms {:.3} draws {draws} verts {count} blend {modes:?} masks {}",
        load.as_secs_f64() * 1e3,
        median(tick),
        median(total),
        plan.mask_count
    );
    Ok(())
}
