//! An experimental Rust port of the KataGo 1.18.1 analysis engine.
//!
//! It answers the same JSON requests as `katago analysis`
//! (`reference/katago-src/docs/Analysis_Engine.md`), inside the calling process: start an
//! [`Engine`], [`Engine::send`] request lines, and receive response lines through a callback.

mod analysis;
mod benchmark;
mod benchmark_games;
pub mod config;
pub mod core;
mod dispatch;
mod engine;
pub mod game;
mod json_format;
mod messages;
pub mod nn;
mod query;
pub mod search;
pub mod selfcheck;
mod trials;

pub use analysis::{KATAGO_GIT_HASH, KATAGO_VERSION, ModelInfo};
pub use engine::{
    ENGINE_NAME, ENGINE_VERSION, Engine, EngineArgs, SkipReason, SkippedBackend, StartError,
    StartInfo,
};
pub use json_format::to_katago_json;
pub use messages::take_messages;
pub use nn::backend::BackendKind;
