// SPDX-License-Identifier: GPL-3.0-or-later
//! Builds a [`Model`] from a parsed document and validates what playback reads.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::document::{read_model_document, Document, ParseOptions};
use crate::error::{Error, Result};
use crate::texture::{
    block_size, decode_bc3, decode_texture, expand_runs, halve, rgba_size, MAX_DIMENSION,
};
use crate::value::Value;

const MAX_MODEL_RGBA_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Screen {
    /// Zero denotes an unspecified canvas axis. The host chooses a fallback.
    pub width: u32,
    pub height: u32,
    pub origin_x: f64,
    pub origin_y: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Icon {
    pub left: u32,
    pub top: u32,
    pub width: u32,
    pub height: u32,
    pub origin_x: f64,
    pub origin_y: f64,
    pub zorder: Option<f64>,
}

/// An atlas holds either decoded `rgba` pixels or retained `bc3` blocks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Texture {
    pub width: u32,
    pub height: u32,
    pub truncated_width: u32,
    pub truncated_height: u32,
    pub chunk_index: u32,
    pub kind: String,
    pub rgba: Vec<u8>,
    pub bc3: Vec<u8>,
    /// How many times `rgba` was halved, see [`Model::halve_atlases`]. The
    /// other fields keep the size in the file.
    pub halvings: u32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Atlas {
    pub texture: Arc<Texture>,
    pub icons: BTreeMap<String, Icon>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VariableKeyContent {
    pub value: f64,
    pub easing: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VariableKey {
    pub time: f64,
    pub kind: i32,
    /// A terminal frame can explicitly have null content.
    pub content: Option<VariableKeyContent>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct VariableTrack {
    pub label: String,
    pub frames: Vec<VariableKey>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Timeline {
    pub label: String,
    pub diff: i32,
    pub last_time: f64,
    pub loop_begin: f64,
    pub loop_end: f64,
    pub variables: Vec<VariableTrack>,
}

#[derive(Clone, Debug)]
pub struct Model {
    pub screen: Screen,
    pub scale: f64,
    pub clear_color: [u8; 4],
    pub base_chara: String,
    pub base_motion: String,
    /// Source and icon form a pair: labels alone need not identify an atlas.
    pub sources: BTreeMap<String, Atlas>,
    pub timelines: Vec<Timeline>,
    pub metadata: Value,
    pub object: Value,
    /// Root easing table. A mesh's `cc` selects an entry by index.
    pub easing: Vec<Value>,
    pub extra_chunks: Vec<Vec<u8>>,
    pub source_icon_renames: Value,
    /// The archives of a composed model in input order. The last one supplies
    /// the player metadata.
    pub archives: Vec<Arc<Model>>,
}

impl Default for Model {
    fn default() -> Self {
        Self {
            screen: Screen::default(),
            scale: 1.0,
            clear_color: [0; 4],
            base_chara: String::new(),
            base_motion: String::new(),
            sources: BTreeMap::new(),
            timelines: Vec::new(),
            metadata: Value::Null,
            object: Value::Null,
            easing: Vec::new(),
            extra_chunks: Vec::new(),
            source_icon_renames: Value::Null,
            archives: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AtlasStorage {
    #[default]
    Decoded,
    /// Keep DXT5 blocks for renderers which sample them directly.
    RetainBc3,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ArchiveRole {
    #[default]
    Standalone,
    Primary,
    Library,
}

impl Texture {
    /// The size of the picture in `rgba`.
    pub fn stored_size(&self) -> (u32, u32) {
        let halved = |v: u32| v.checked_shr(self.halvings).unwrap_or(0).max(1);
        (halved(self.width), halved(self.height))
    }
}

impl Model {
    /// Loads a standalone model with decoded atlases. A missing key of an
    /// encrypted file is recovered from its header where possible.
    pub fn load(bytes: &[u8], options: &mut ParseOptions) -> Result<Model> {
        Self::load_with(
            bytes,
            options,
            AtlasStorage::default(),
            ArchiveRole::default(),
        )
    }

    pub fn load_with(
        bytes: &[u8],
        options: &mut ParseOptions,
        storage: AtlasStorage,
        role: ArchiveRole,
    ) -> Result<Model> {
        let (document, first_string) = read_model_document(bytes, options)?;
        let budget = MAX_MODEL_RGBA_BYTES.max(options.limits.max_file_bytes);
        build(document, storage, role, budget, &first_string)
    }

    /// Loads a model that is spread over several files, such as a body, a head
    /// and shared timelines. Each file keeps its own atlases, curves and
    /// motions: a layer looks in the file it comes from first. The last file
    /// with player metadata supplies it.
    pub fn compose(files: &[&[u8]], options: &mut ParseOptions) -> Result<Model> {
        if let [file] = files {
            return Self::load(file, options);
        }
        let documents = files
            .iter()
            .map(|file| read_model_document(file, options))
            .collect::<Result<Vec<_>>>()?;
        let budget = MAX_MODEL_RGBA_BYTES.max(options.limits.max_file_bytes);
        compose(documents, budget)
    }

    /// Halves every atlas `times` times to save memory. Icons and meshes keep
    /// their coordinates. Call it before the model is shared: atlases in use
    /// elsewhere stay as they are.
    pub fn halve_atlases(&mut self, times: u32) -> Result<()> {
        for archive in self.archives.iter_mut().filter_map(Arc::get_mut) {
            archive.halve_atlases(times)?;
        }
        let textures = self.sources.values_mut().map(|a| &mut a.texture);
        for texture in textures.filter_map(Arc::get_mut) {
            if !texture.bc3.is_empty() {
                texture.rgba = decode_bc3(texture.width, texture.height, &texture.bc3)?;
                texture.bc3 = Vec::new();
            }
            for _ in 0..times {
                let (width, height) = texture.stored_size();
                if (width, height) == (1, 1) {
                    break;
                }
                texture.rgba = halve(&texture.rgba, width, height);
                texture.halvings += 1;
            }
        }
        Ok(())
    }

    pub fn primary_archive(&self) -> &Model {
        self.archives.last().map_or(self, |archive| archive)
    }

    pub(crate) fn has_base_motion(&self) -> bool {
        let primary = self.primary_archive();
        let has = |archive: &Model| {
            archive
                .object
                .find(&primary.base_chara)
                .and_then(|actor| actor.find("motion"))
                .and_then(|motions| motions.find(&primary.base_motion))
                .is_some()
        };
        if self.archives.is_empty() {
            has(self)
        } else {
            self.archives.iter().any(|archive| has(archive))
        }
    }
}

fn invalid(message: &str, name: &str) -> Error {
    Error::invalid(format!("PSB model: {message} {name}"))
}

fn field<'a>(owner: &'a Value, key: &str) -> Result<&'a Value> {
    owner.find(key).ok_or_else(|| invalid("missing", key))
}

fn array<'a>(value: &'a Value, name: &str) -> Result<&'a [Value]> {
    value.as_array().ok_or_else(|| invalid("invalid", name))
}

fn object<'a>(value: &'a Value, name: &str) -> Result<&'a BTreeMap<String, Value>> {
    value.as_object().ok_or_else(|| invalid("invalid", name))
}

fn list<'a>(owner: &'a Value, key: &str) -> Result<&'a [Value]> {
    array(field(owner, key)?, key)
}

fn label<'a>(owner: &'a Value, key: &str) -> Result<&'a str> {
    field(owner, key)?
        .as_str()
        .ok_or_else(|| invalid("invalid", key))
}

fn number(value: &Value, name: &str) -> Result<f64> {
    match *value {
        Value::Int(n) => Ok(n as f64),
        Value::Real(n) if n.is_finite() => Ok(n),
        _ => Err(invalid("expected finite", name)),
    }
}

fn scalar(owner: &Value, key: &str) -> Result<f64> {
    number(field(owner, key)?, key)
}

/// A number which is integral and fits `T`.
fn whole<T: TryFrom<i64>>(owner: &Value, key: &str) -> Result<T> {
    let n = scalar(owner, key)?;
    // The casts are exact for every integral value of a 32 bit type, and
    // saturated values fail the conversion.
    Some(n)
        .filter(|n| n.trunc() == *n)
        .and_then(|n| T::try_from(n as i64).ok())
        .ok_or_else(|| invalid("invalid integral", key))
}

fn timeline(entry: &Value) -> Result<Timeline> {
    let mut result = Timeline {
        label: label(entry, "label")?.to_owned(),
        // PSB v2 writers omit "diff" for ordinary timelines.
        diff: match entry.find("diff") {
            Some(_) => whole(entry, "diff")?,
            None => 0,
        },
        last_time: scalar(entry, "lastTime")?,
        loop_begin: scalar(entry, "loopBegin")?,
        loop_end: scalar(entry, "loopEnd")?,
        variables: Vec::new(),
    };
    for variable in list(entry, "variableList")? {
        let mut track = VariableTrack {
            label: label(variable, "label")?.to_owned(),
            frames: Vec::new(),
        };
        for key in list(variable, "frameList")? {
            let time = scalar(key, "time")?;
            let kind = whole(key, "type")?;
            if track.frames.last().is_some_and(|last| time < last.time) {
                return Err(Error::invalid("PSB model: unordered variable keyframes"));
            }
            let content = field(key, "content")?;
            let content = if content.is_null() {
                None
            } else {
                Some(VariableKeyContent {
                    value: scalar(content, "value")?,
                    easing: scalar(content, "easing")?,
                })
            };
            track.frames.push(VariableKey {
                time,
                kind,
                content,
            });
        }
        result.variables.push(track);
    }
    Ok(result)
}

fn validate_layers(layers: &[Value], easing_count: usize) -> Result<()> {
    for layer in layers {
        whole::<i32>(layer, "type")?;
        whole::<i32>(layer, "coordinate")?;
        for frame in list(layer, "frameList")? {
            scalar(frame, "time")?;
            whole::<i32>(frame, "type")?;
            let Some(content) = frame.find("content").filter(|c| !c.is_null()) else {
                continue;
            };
            object(content, "layer frame content")?;
            let Some(mesh) = content.find("mesh").filter(|m| !m.is_null()) else {
                continue;
            };
            let points = field(mesh, "bp")?;
            if !points.is_null() {
                for point in array(points, "bp")? {
                    number(point, "bp")?;
                }
            }
            match *field(mesh, "cc")? {
                Value::Null => {}
                Value::Int(n) if usize::try_from(n).is_ok_and(|n| n < easing_count) => {}
                _ => return Err(Error::invalid("PSB model: invalid mesh easing index")),
            }
        }
        validate_layers(list(layer, "children")?, easing_count)?;
    }
    Ok(())
}

fn validate_objects(model: &Model, standalone: bool) -> Result<()> {
    for character in object(&model.object, "object")?.values() {
        let motions = object(field(character, "motion")?, "motion")?;
        for motion in motions.values() {
            for parameter in list(motion, "parameter")? {
                label(parameter, "id")?;
                scalar(parameter, "rangeBegin")?;
                scalar(parameter, "rangeEnd")?;
                scalar(parameter, "division")?;
            }
            validate_layers(list(motion, "layer")?, model.easing.len())?;
        }
    }
    if standalone {
        let found = match model.object.find(&model.base_chara) {
            Some(base) => field(base, "motion")?.find(&model.base_motion).is_some(),
            None => false,
        };
        if !found {
            return Err(Error::invalid("PSB model: base motion is unavailable"));
        }
    }
    Ok(())
}

struct AtlasLoader<'a> {
    chunks: Vec<Vec<u8>>,
    spec: &'a str,
    storage: AtlasStorage,
    /// Consumers per chunk, counted up to two. Empty for a single atlas.
    chunk_uses: Vec<u8>,
    total_rgba: usize,
    budget: usize,
    first_string: &'a str,
}

impl AtlasLoader<'_> {
    fn atlas(&mut self, source: &Value) -> Result<Atlas> {
        let descriptor = field(source, "texture")?;
        // Every integer type selects string table entry zero, whatever its
        // numeric value.
        let kind = match field(descriptor, "type")? {
            Value::Int(_) => self.first_string,
            _ => label(descriptor, "type")?,
        };
        let width: u32 = whole(descriptor, "width")?;
        let height: u32 = whole(descriptor, "height")?;
        let truncated = |key, full| match descriptor.find(key) {
            Some(_) => whole::<u32>(descriptor, key),
            None => Ok(full),
        };
        let mut texture = Texture {
            width,
            height,
            truncated_width: truncated("truncated_width", width)?,
            truncated_height: truncated("truncated_height", height)?,
            kind: kind.to_owned(),
            ..Texture::default()
        };
        if texture.truncated_width > width || texture.truncated_height > height {
            return Err(Error::invalid(
                "PSB model: truncated texture exceeds storage",
            ));
        }
        let size = rgba_size(width, height)?;
        if size > self.budget - self.total_rgba {
            return Err(Error::limit("PSB model: total atlas budget exceeded"));
        }
        self.total_rgba += size;
        let &Value::Chunk(chunk) = field(descriptor, "pixel")? else {
            return Err(invalid("invalid", "texture pixel"));
        };
        texture.chunk_index = chunk;
        let chunk = chunk as usize;
        if chunk >= self.chunks.len() {
            return Err(Error::invalid("PSB model: missing texture chunk"));
        }
        let mut icons = BTreeMap::new();
        for (name, value) in object(field(source, "icon")?, "icon")? {
            let mut icon = Icon {
                left: whole(value, "left")?,
                top: whole(value, "top")?,
                width: whole(value, "width")?,
                height: whole(value, "height")?,
                origin_x: scalar(value, "originX")?,
                origin_y: scalar(value, "originY")?,
                zorder: None,
            };
            if let Some(metadata) = value.find("metadata").filter(|m| !m.is_null()) {
                object(metadata, "icon metadata")?;
                if let Some(z) = metadata.find("zorder") {
                    icon.zorder = Some(number(z, "zorder")?);
                }
            }
            if icon.left > width
                || icon.width > width - icon.left
                || icon.top > height
                || icon.height > height - icon.top
            {
                return Err(Error::invalid("PSB model: icon lies outside atlas"));
            }
            icons.insert(name.clone(), icon);
        }
        if self.storage == AtlasStorage::RetainBc3 && texture.kind == "DXT5" {
            if self.chunks[chunk].len() != block_size(width, height) {
                return Err(Error::invalid("PSB model: BC3 chunk length mismatch"));
            }
            let unique = self.chunk_uses.get(chunk).is_none_or(|&uses| uses == 1);
            texture.bc3 = if unique {
                std::mem::take(&mut self.chunks[chunk])
            } else {
                self.chunks[chunk].clone()
            };
        } else {
            let packed = descriptor.find("compress").and_then(Value::as_str) == Some("RL");
            let expanded = if packed {
                Some(expand_runs(&self.chunks[chunk], &texture.kind, size)?)
            } else {
                None
            };
            let bytes = expanded.as_ref().unwrap_or(&self.chunks[chunk]);
            texture.rgba = decode_texture(width, height, &texture.kind, self.spec, bytes)?;
        }
        Ok(Atlas {
            texture: Arc::new(texture),
            icons,
        })
    }
}

fn canvas_axis(screen: &Value, key: &str) -> Result<u32> {
    let Some(axis) = screen.find(key) else {
        return Ok(0);
    };
    if number(axis, key)? <= 0.0 {
        return Ok(0);
    }
    let result = whole(screen, key)?;
    if result > MAX_DIMENSION {
        return Err(Error::limit("PSB model: canvas dimension exceeds limit"));
    }
    Ok(result)
}

fn compose(documents: Vec<(Document, String)>, budget: usize) -> Result<Model> {
    let has_base = |(document, _): &(Document, String)| {
        let metadata = document.root.find("metadata");
        metadata.and_then(|m| m.find("base")).is_some()
    };
    let primary = documents
        .iter()
        .rposition(has_base)
        .ok_or_else(|| invalid("missing", "metadata"))?;
    let mut archives = Vec::with_capacity(documents.len());
    for (index, (document, first_string)) in documents.into_iter().enumerate() {
        let role = if index == primary {
            ArchiveRole::Primary
        } else {
            ArchiveRole::Library
        };
        let storage = AtlasStorage::default();
        archives.push(Arc::new(build(
            document,
            storage,
            role,
            budget,
            &first_string,
        )?));
    }
    let primary = archives.remove(primary);
    let model = Model {
        screen: primary.screen,
        archives: archives.into_iter().chain([primary]).collect(),
        ..Model::default()
    };
    if !model.has_base_motion() {
        return Err(Error::invalid("PSB model: base motion is unavailable"));
    }
    if model.archives.iter().all(|a| a.sources.is_empty()) {
        return Err(Error::invalid("PSB model: missing texture atlas"));
    }
    Ok(model)
}

fn build(
    document: Document,
    storage: AtlasStorage,
    role: ArchiveRole,
    budget: usize,
    first_string: &str,
) -> Result<Model> {
    let mut model = Model::default();
    let Value::Object(mut root) = document.root else {
        return Err(invalid("invalid", "root"));
    };
    if let Some(screen) = root.get("screenSize") {
        object(screen, "screenSize")?;
        model.screen.width = canvas_axis(screen, "width")?;
        model.screen.height = canvas_axis(screen, "height")?;
        if let Some(x) = screen.find("originX") {
            model.screen.origin_x = number(x, "originX")?;
        }
        if let Some(y) = screen.find("originY") {
            model.screen.origin_y = number(y, "originY")?;
        }
    }
    match root.remove("easing") {
        Some(Value::Array(curves)) => model.easing = curves,
        Some(_) => return Err(invalid("invalid", "easing")),
        None => {}
    }
    model.object = match root.remove("object") {
        Some(objects) => objects,
        None if role == ArchiveRole::Standalone => return Err(invalid("missing", "object")),
        None => Value::Object(BTreeMap::new()),
    };
    if let Some(renames) = root.remove("sourceIconRenameMap") {
        model.source_icon_renames = renames;
    }
    model.extra_chunks = document.extra_chunks;
    if role != ArchiveRole::Library {
        model.metadata = root
            .remove("metadata")
            .ok_or_else(|| invalid("missing", "metadata"))?;
        let metadata = &model.metadata;
        model.scale = scalar(metadata, "scale")?;
        if let Some(color) = metadata.find("suitableClearColor") {
            model.clear_color = [
                whole(color, "r")?,
                whole(color, "g")?,
                whole(color, "b")?,
                match color.find("a") {
                    Some(_) => whole(color, "a")?,
                    None => 0,
                },
            ];
        }
        let base = field(metadata, "base")?;
        model.base_chara = label(base, "chara")?.to_owned();
        model.base_motion = label(base, "motion")?.to_owned();
        for entry in list(metadata, "timelineControl")? {
            model.timelines.push(timeline(entry)?);
        }
    }
    let standalone = role == ArchiveRole::Standalone;
    validate_objects(&model, standalone)?;
    if let Some(sources) = root.get("source") {
        let entries = object(sources, "source")?;
        let mut chunk_uses = Vec::new();
        if storage == AtlasStorage::RetainBc3 && entries.len() > 1 {
            chunk_uses.resize(document.chunks.len(), 0u8);
            // Count every consumer, including atlases that will decode.
            for source in entries.values() {
                let pixel = source.find("texture").and_then(|t| t.find("pixel"));
                if let Some(&Value::Chunk(chunk)) = pixel {
                    if let Some(uses) = chunk_uses.get_mut(chunk as usize) {
                        *uses = 2.min(*uses + 1);
                    }
                }
            }
        }
        let mut loader = AtlasLoader {
            chunks: document.chunks,
            spec: root.get("spec").and_then(Value::as_str).unwrap_or(""),
            storage,
            chunk_uses,
            total_rgba: 0,
            budget,
            first_string,
        };
        for (name, source) in entries {
            model.sources.insert(name.clone(), loader.atlas(source)?);
        }
    }
    if standalone && model.sources.is_empty() {
        return Err(Error::invalid("PSB model: missing texture atlas"));
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map<const N: usize>(entries: [(&str, Value); N]) -> Value {
        Value::Object(entries.map(|(k, v)| (k.to_owned(), v)).into())
    }

    fn document() -> Document {
        let icon = map([
            ("left", Value::Int(0)),
            ("top", Value::Int(0)),
            ("width", Value::Int(4)),
            ("height", Value::Real(4.0)),
            ("originX", Value::Int(2)),
            ("originY", Value::Int(2)),
        ]);
        let texture = map([
            ("type", Value::Int(7)),
            ("width", Value::Int(4)),
            ("height", Value::Int(4)),
            ("pixel", Value::Chunk(0)),
        ]);
        let source = map([("texture", texture), ("icon", map([("i", icon)]))]);
        Document {
            root: map([("source", map([("s", source)]))]),
            chunks: vec![vec![0; 16]],
            ..Document::default()
        }
    }

    #[test]
    fn library_atlas_storage() {
        let load = |storage, role| build(document(), storage, role, 1024, "DXT5");
        let library = load(AtlasStorage::Decoded, ArchiveRole::Library).unwrap();
        let atlas = &library.sources["s"];
        assert_eq!(atlas.texture.rgba.len(), 64);
        assert_eq!(atlas.icons["i"].height, 4);
        assert!(!library.has_base_motion());
        let retained = load(AtlasStorage::RetainBc3, ArchiveRole::Library).unwrap();
        assert_eq!(retained.sources["s"].texture.bc3.len(), 16);
        assert!(load(AtlasStorage::Decoded, ArchiveRole::Standalone).is_err());
    }

    #[test]
    fn composed_files_keep_their_own_atlases() {
        let motion = |name: &str| {
            let motions = map([(
                name,
                map(["layer", "parameter"].map(|k| (k, Value::Array(Vec::new())))),
            )]);
            ("object", map([("c", map([("motion", motions)]))]))
        };
        let base =
            map([("chara", "c"), ("motion", "all")].map(|(k, v)| (k, Value::String(v.to_owned()))));
        let metadata = map([
            ("scale", Value::Int(1)),
            ("base", base),
            ("timelineControl", Value::Array(Vec::new())),
        ]);
        let part = |entry: (&str, Value)| {
            let mut part = document();
            if let Value::Object(root) = &mut part.root {
                root.insert(entry.0.to_owned(), entry.1);
            }
            (part, "DXT5".to_owned())
        };
        let files = || {
            [
                ("metadata", metadata.clone()),
                motion("all"),
                motion("head"),
            ]
            .map(part)
            .to_vec()
        };
        let model = compose(files(), 1024).unwrap();
        // The file with the metadata moves to the end.
        assert_eq!(model.archives.len(), 3);
        assert_eq!(model.primary_archive().base_motion, "all");
        let textures: Vec<_> = model
            .archives
            .iter()
            .map(|a| Arc::as_ptr(&a.sources["s"].texture))
            .collect();
        assert!(textures[0] != textures[1] && textures[1] != textures[2]);
        let mut incomplete = files();
        incomplete.remove(1);
        assert!(compose(incomplete, 1024).is_err());
        assert!(compose(files().split_off(1), 1024).is_err());
    }

    #[test]
    fn integral_fields() {
        let owner = map([("a", Value::Real(1.5)), ("b", Value::Int(1 << 32))]);
        assert!(whole::<i32>(&owner, "a").is_err());
        assert!(whole::<u32>(&owner, "b").is_err());
    }
}
