# MikageMotion

E-mote (PSB) character runtime in Rust, used by Mikage for Silky, YU-RIS, SiglusEngine and Artemis games.

- `crates/mikage-motion`: loads models, plays timelines, physics and wind, and produces a draw list. No GPU code.
- `crates/mikage-motion-wgpu`: draws that list with wgpu. Metal is the main target.

The CPU only decides poses. A frame plan holds matrices and Bezier control points, the vertex shader bends the sprites, and masks use the stencil buffer. Plans can be built on one thread and drawn on another.

```rust
let model = Arc::new(Model::load(&bytes, &mut ParseOptions::default())?);
let mut player = Player::new(model)?;
player.play_timeline("name", PlayFlags::default())?;

// Every frame. Time is in 1/60 s.
player.progress(1.0)?;
let plan = player.frame_plan(width, height)?;
renderer.render(&mut encoder, &plan, &texture, Load::Transparent)?;
```

`Model::compose` loads a character that is spread over several files, such as a body, a head and shared timelines. The key of an encrypted file is found from the file itself when none is given.

wgpu 25 is the default. For wgpu 30, use `default-features = false, features = ["wgpu-30"]`. Other renderers can take plain vertices from `FramePlan::tessellate`.

GPL-3.0-or-later. Based on [Serica](https://github.com/PorisRora/Serica); see [NOTICE.md](NOTICE.md).
