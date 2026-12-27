//! phidias: a 3D engine in one small program.
fn main() { phidias::cli::run("phidias", std::env::args().skip(1).collect()) }
