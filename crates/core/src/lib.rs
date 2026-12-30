//! Pythia core: a small, dependency-light engine that loads Llama-family
//! models (Llama 2/3, SmolLM, Mistral, Qwen2/2.5, Qwen3, Gemma 3) from safetensors, fine-tunes
//! them (LoRA or full), and generates text. The same code compiles natively
//! (multithreaded with the `parallel` feature) and to WebAssembly.
// the threaded WebAssembly build (nightly features through RUSTC_BOOTSTRAP) parks helpers with atomic waits
#![cfg_attr(all(target_arch = "wasm32", target_feature = "atomics"), feature(stdarch_wasm_atomic_wait))]
#[macro_use]
pub mod util;
pub mod gemm;
pub mod config;
pub mod safetensors;
mod learn;
pub mod model;
pub mod tokenizer;
pub mod train;
pub mod trick;
pub mod generate;
pub mod export;
pub mod gguf;
pub mod io;
pub mod xarchive;
#[cfg(feature = "archive")]
pub mod pack;
pub mod eight;
pub mod block;
#[cfg(not(target_arch = "wasm32"))] mod press;
pub mod big;
pub mod delta;
#[cfg(not(target_arch = "wasm32"))]
pub mod shelf;
#[cfg(not(target_arch = "wasm32"))]
pub mod crew;
#[cfg(feature = "chat")]
pub mod chat;
#[cfg(feature = "chat")]
pub mod lesson;
#[cfg(feature = "chat")]
pub mod skill;

pub use config::Cfg;
pub use model::{Grads, Model, Ws};
pub use tokenizer::Tokenizer;

pub type Res<T> = Result<T, String>;
