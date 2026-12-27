//! Phidias: a 3D engine in one small program, named after the sculptor of the Parthenon, who also gave the golden ratio its letter.
pub mod math;
pub mod geom;
pub type Res<T> = Result<T, String>;
pub mod bvh;
pub mod scene;
pub mod trace;
pub mod post;
pub mod font;
pub mod flat;
pub mod melt;
pub mod forms;
pub mod file;
pub mod lang;
pub mod say;
pub mod world;
#[cfg(target_arch = "wasm32")]
pub mod web;
pub mod card;
#[cfg(not(target_arch = "wasm32"))]
pub mod cli;
#[cfg(feature = "gpu")]
pub mod gpu;
