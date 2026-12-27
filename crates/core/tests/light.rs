//! The 4-bit files against the full weights they come from. Needs the network, so it is not part of the usual tests:
//! PYTHIA_LIGHT_DIR=folder cargo test --release -p pythia-core --all-features --test light -- --ignored --nocapture
//! The folder holds, for each model, config.json, tokenizer.json, model.safetensors, and light/ with model.gguf.
use pythia_core::{generate::{generate, Sampler}, io};
use std::{fs, path::Path};

#[test]
#[ignore]
fn light_weights_say_what_the_full_ones_say() {
    let root = std::env::var("PYTHIA_LIGHT_DIR").expect("PYTHIA_LIGHT_DIR"); let mut n = 0;
    for (repo, _) in io::LIGHT {
        let d = Path::new(&root).join(repo.replace('/', "--")); if !d.join("model.safetensors").exists() { println!("{repo}: not here"); continue } let l = d.join("light"); for f in ["config.json", "tokenizer.json"] { fs::copy(d.join(f), l.join(f)).unwrap(); }
        let (mut full, tok) = io::load_dir(&d).unwrap(); let (mut light, _) = io::load_dir(&l).unwrap(); assert_eq!(full.n_params(), light.n_params()); let ids = tok.encode("The capital of France is the city of", false); let s = Sampler { temperature: 0.0, top_k: 1, top_p: 1.0, repeat_penalty: 1.0 };
        let say = |m| tok.decode(&generate(m, &ids, 12, &s, 0, &[], |_| true), true); let (a, b) = (say(&mut full), say(&mut light)); println!("{repo}: {a:?} | in 4 bits: {b:?}"); assert!(b.contains("Paris"), "{b}"); n += 1;
    }
    assert!(n > 0);
}
