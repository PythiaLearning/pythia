fn main() {
    // the keyboard's layout is read from this one: named here so that a build from another system finds it too
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") { println!("cargo:rustc-link-lib=framework=CoreServices") }
    tauri_build::build() }
