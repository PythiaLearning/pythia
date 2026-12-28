//! The agent built on the Pythia engine.
//!
//! Four layers, kept separate on purpose:
//! - `chain`: reads a token on Robinhood Chain (holders, launch, liquidity, deployer) and checks it against
//!   the user's rules. No key, no account: the public node and the public explorer.
//! - `tools`: deterministic Rust functions with JSON in and JSON out. They compute every number;
//!   the model never invents one.
//! - `calls` + `run`: the loop. The model, rendered with its own chat template, decides which tool to
//!   call; the call is parsed, run, and its result fed back, until the model answers.
//! - `memory`: the user's rules and past verdicts, kept on disk and brought into each new question.
//!
//! Every finished run is a conversation in the exact format `pythia train` reads, so the user's own
//! investigations (with their corrections) become the data the model is fine-tuned on.
pub mod chain;
pub mod judge;
pub mod pons;
pub mod watch;
pub mod tools;
pub mod calls;
pub mod memory;
pub mod run;

pub type Res<T> = Result<T, String>;
