//! A net's header in a file of its own: what the engine reads of a model apart from its
//! weights. Not in KataGo (DIFFERENCES.md): with it and the model compiled for Core ML, a
//! device that runs its nets on the Neural Engine alone, an iPad, starts without the model
//! file, which it then need not hold or read.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::backend::ModelHeader;
use super::desc::{ModelDesc, ModelError, ModelPostProcessParams};

/// How a header file's name ends, after the model's internal name.
pub const NET_HEADER_SUFFIX: &str = ".kosumi-net.json";

/// The format written, and the only one read.
const FORMAT: i64 = 1;

/// A model without its weights: [`ModelHeader`], the sizes of its inputs and outputs, and
/// which model file it was taken from.
#[derive(Debug, Clone, PartialEq)]
pub struct NetHeader {
    /// What the evaluator reads to prepare inputs and decode outputs.
    pub model: ModelHeader,
    /// Channels of the spatial input.
    pub num_input_channels: usize,
    /// Channels of the global input.
    pub num_input_global_channels: usize,
    /// Channels of the value output.
    pub num_value_channels: usize,
    /// Channels of the score value output.
    pub num_score_value_channels: usize,
    /// Channels of the ownership output.
    pub num_ownership_channels: usize,
    /// KataGo `ModelDesc::metaEncoderVersion`, over 0 for a model that takes a human SL profile.
    pub meta_encoder_version: i32,
    /// Whether the trunk has transformer blocks, which the Neural Engine runs very slowly.
    pub has_transformer: bool,
    /// The SHA-256 of the model file the header was taken from, in lowercase hex.
    pub sha256: String,
    /// That file's name, without its folder.
    pub source_file: String,
}

impl From<&ModelDesc> for NetHeader {
    fn from(desc: &ModelDesc) -> Self {
        let count = |channels: i32| usize::try_from(channels).unwrap_or(0);
        Self {
            model: ModelHeader::from(desc),
            num_input_channels: count(desc.num_input_channels),
            num_input_global_channels: count(desc.num_input_global_channels),
            num_value_channels: count(desc.num_value_channels),
            num_score_value_channels: count(desc.num_score_value_channels),
            num_ownership_channels: count(desc.num_ownership_channels),
            meta_encoder_version: desc.meta_encoder_version,
            has_transformer: super::onnx::has_transformer(&desc.trunk.blocks),
            sha256: desc.sha256.clone(),
            source_file: String::new(),
        }
    }
}

fn bad(what: impl std::fmt::Display) -> ModelError {
    ModelError(format!("net header: {what}"))
}

/// The multipliers as JSON, the f32 one widened, which reads back to the same f32.
fn post_process_json(p: &ModelPostProcessParams) -> Value {
    json!({
        "tdScoreMultiplier": p.td_score_multiplier,
        "scoreMeanMultiplier": p.score_mean_multiplier,
        "scoreStdevMultiplier": p.score_stdev_multiplier,
        "leadMultiplier": p.lead_multiplier,
        "varianceTimeMultiplier": p.variance_time_multiplier,
        "shorttermValueErrorMultiplier": p.shortterm_value_error_multiplier,
        "shorttermScoreErrorMultiplier": p.shortterm_score_error_multiplier,
        "outputScaleMultiplier": f64::from(p.output_scale_multiplier),
    })
}

/// A JSON object's fields, read by name with an error that names the one missing or mistyped.
struct Fields<'a>(&'a Value);

impl Fields<'_> {
    fn get(&self, name: &str) -> Result<&Value, ModelError> {
        self.0.get(name).ok_or_else(|| bad(format!("no {name}")))
    }

    fn f64(&self, name: &str) -> Result<f64, ModelError> {
        self.get(name)?
            .as_f64()
            .ok_or_else(|| bad(format!("{name} is not a number")))
    }

    fn i64(&self, name: &str) -> Result<i64, ModelError> {
        self.get(name)?
            .as_i64()
            .ok_or_else(|| bad(format!("{name} is not an integer")))
    }

    fn i32(&self, name: &str) -> Result<i32, ModelError> {
        i32::try_from(self.i64(name)?).map_err(|_| bad(format!("{name} is out of range")))
    }

    fn count(&self, name: &str) -> Result<usize, ModelError> {
        usize::try_from(self.i64(name)?).map_err(|_| bad(format!("{name} is out of range")))
    }

    fn bool(&self, name: &str) -> Result<bool, ModelError> {
        self.get(name)?
            .as_bool()
            .ok_or_else(|| bad(format!("{name} is not true or false")))
    }

    fn string(&self, name: &str) -> Result<String, ModelError> {
        self.get(name)?
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| bad(format!("{name} is not a string")))
    }
}

fn post_process_from(v: &Value) -> Result<ModelPostProcessParams, ModelError> {
    let f = Fields(v);
    Ok(ModelPostProcessParams {
        td_score_multiplier: f.f64("tdScoreMultiplier")?,
        score_mean_multiplier: f.f64("scoreMeanMultiplier")?,
        score_stdev_multiplier: f.f64("scoreStdevMultiplier")?,
        lead_multiplier: f.f64("leadMultiplier")?,
        variance_time_multiplier: f.f64("varianceTimeMultiplier")?,
        shortterm_value_error_multiplier: f.f64("shorttermValueErrorMultiplier")?,
        shortterm_score_error_multiplier: f.f64("shorttermScoreErrorMultiplier")?,
        // Written from an f32, so this narrows to the same one.
        #[expect(
            clippy::cast_possible_truncation,
            reason = "an f32 widened when written"
        )]
        output_scale_multiplier: f.f64("outputScaleMultiplier")? as f32,
    })
}

impl NetHeader {
    /// The header's file name: the model's internal name and [`NET_HEADER_SUFFIX`].
    #[must_use]
    pub fn file_name(&self) -> String {
        format!("{}{NET_HEADER_SUFFIX}", self.model.name)
    }

    /// The header as the text of its file.
    #[must_use]
    pub fn to_text(&self) -> String {
        let m = &self.model;
        let value = json!({
            "format": FORMAT,
            "name": m.name,
            "modelVersion": m.model_version,
            "numInputChannels": self.num_input_channels,
            "numInputGlobalChannels": self.num_input_global_channels,
            "numInputMetaChannels": m.num_input_meta_channels,
            "numPolicyChannels": m.num_policy_channels,
            "numValueChannels": self.num_value_channels,
            "numScoreValueChannels": self.num_score_value_channels,
            "numOwnershipChannels": self.num_ownership_channels,
            "metaEncoderVersion": self.meta_encoder_version,
            "hasTransformer": self.has_transformer,
            "preferPassAliveUnderSuicideRules": m.prefer_pass_alive_under_suicide_rules,
            "preferExcludeTerritoryAdjacentToAtari": m.prefer_exclude_territory_adjacent_to_atari,
            "postProcessParams": post_process_json(&m.post_process_params),
            "sha256": self.sha256,
            "sourceFile": self.source_file,
        });
        let mut text = serde_json::to_string_pretty(&value).expect("JSON values serialize");
        text.push('\n');
        text
    }

    /// Reads the text of a header file.
    ///
    /// # Errors
    ///
    /// The text is not JSON, is of another format, or lacks a field.
    pub fn from_text(text: &str) -> Result<Self, ModelError> {
        let value: Value = serde_json::from_str(text).map_err(bad)?;
        let f = Fields(&value);
        let format = f.i64("format")?;
        if format != FORMAT {
            return Err(bad(format!(
                "format {format} is not the format {FORMAT} this engine reads"
            )));
        }
        let model = ModelHeader {
            name: f.string("name")?,
            model_version: f.i32("modelVersion")?,
            num_input_meta_channels: f.count("numInputMetaChannels")?,
            num_policy_channels: f.count("numPolicyChannels")?,
            post_process_params: post_process_from(f.get("postProcessParams")?)?,
            prefer_pass_alive_under_suicide_rules: f.bool("preferPassAliveUnderSuicideRules")?,
            prefer_exclude_territory_adjacent_to_atari: f
                .bool("preferExcludeTerritoryAdjacentToAtari")?,
        };
        Ok(Self {
            model,
            num_input_channels: f.count("numInputChannels")?,
            num_input_global_channels: f.count("numInputGlobalChannels")?,
            num_value_channels: f.count("numValueChannels")?,
            num_score_value_channels: f.count("numScoreValueChannels")?,
            num_ownership_channels: f.count("numOwnershipChannels")?,
            meta_encoder_version: f.i32("metaEncoderVersion")?,
            has_transformer: f.bool("hasTransformer")?,
            sha256: f.string("sha256")?,
            source_file: f.string("sourceFile")?,
        })
    }

    /// Reads a header file.
    ///
    /// # Errors
    ///
    /// The file could not be read, or as [`Self::from_text`].
    pub fn read(path: &Path) -> Result<Self, ModelError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| ModelError(format!("Could not open file {}: {e}", path.display())))?;
        Self::from_text(&text).map_err(|e| ModelError(format!("{}: {}", path.display(), e.0)))
    }
}

/// Whether `path` names a header file and not a model file.
#[must_use]
pub fn is_net_header(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.to_lowercase().ends_with(NET_HEADER_SUFFIX))
}

/// Writes the header of the model file `model` into `dir`, and gives the file written.
///
/// # Errors
///
/// The model could not be read or the file not written.
pub fn write_net_header(model: &Path, dir: &Path) -> Result<PathBuf, ModelError> {
    let desc = ModelDesc::load(model)?;
    let mut header = NetHeader::from(&desc);
    header.source_file = model
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let path = dir.join(header.file_name());
    std::fs::create_dir_all(dir)
        .and_then(|()| std::fs::write(&path, header.to_text()))
        .map_err(|e| ModelError(format!("Could not write {}: {e}", path.display())))?;
    Ok(path)
}

/// A net as the engine starts it: the model read from its file, or its header alone, which
/// only the Neural Engine runs, from the model compiled for Core ML.
#[derive(Debug, Clone)]
pub(crate) enum Net {
    Model(Box<ModelDesc>),
    Header(NetHeader),
}

impl Net {
    /// Reads the model file or header file at `path`.
    ///
    /// # Errors
    ///
    /// As [`ModelDesc::load`] or [`NetHeader::read`].
    pub(crate) fn load(path: &Path) -> Result<Self, ModelError> {
        if is_net_header(path) {
            NetHeader::read(path).map(Self::Header)
        } else {
            ModelDesc::load(path).map(|d| Self::Model(Box::new(d)))
        }
    }

    /// The model's internal name.
    pub(crate) fn name(&self) -> &str {
        match self {
            Self::Model(d) => &d.name,
            Self::Header(h) => &h.model.name,
        }
    }

    /// The model's version.
    pub(crate) fn model_version(&self) -> i32 {
        match self {
            Self::Model(d) => d.model_version,
            Self::Header(h) => h.model.model_version,
        }
    }

    /// KataGo `ModelDesc::metaEncoderVersion`.
    pub(crate) fn meta_encoder_version(&self) -> i32 {
        match self {
            Self::Model(d) => d.meta_encoder_version,
            Self::Header(h) => h.meta_encoder_version,
        }
    }

    /// The model with its weights, which a header alone lacks.
    #[cfg(test)]
    pub(crate) fn desc(&self) -> Option<&ModelDesc> {
        match self {
            Self::Model(d) => Some(d),
            Self::Header(_) => None,
        }
    }

    /// Whether only the header is at hand, so that only the Neural Engine runs the net.
    pub(crate) fn is_header_only(&self) -> bool {
        matches!(self, Self::Header(_))
    }

    /// Whether the trunk has transformer blocks, which the Neural Engine runs very slowly.
    pub(crate) fn has_transformer(&self) -> bool {
        match self {
            Self::Model(d) => super::onnx::has_transformer(&d.trunk.blocks),
            Self::Header(h) => h.has_transformer,
        }
    }
}

#[cfg(test)]
#[path = "net_header_tests.rs"]
mod tests;
