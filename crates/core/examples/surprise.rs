//! How well a model used in place foresees a text, counted like llama-perplexity: pieces of 512 tokens, the second half of each.
//! cargo run --release -p pythia-core --features parallel --example surprise -- FOLDER TEXT [pieces 8]
use pythia_core::{io, model::*, util::*};
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect(); let (mut m, tok) = io::load_dir_lazy(a[0].as_ref()).unwrap(); m.quicken().unwrap(); let ids = tok.encode(&std::fs::read_to_string(&a[1]).unwrap(), false); let v = m.cfg.vocab; let (mut s, mut n) = (0f64, 0);
    for c in ids.chunks_exact(512).take(a.get(2).map_or(8, |x| x.parse().unwrap())) { let lg = m.infer_last(c, &mut KvCache::new(&m), 256);
        for i in 0..255 { let r = &lg[i * v..i * v + v]; let mx = vmax(r); let z: f64 = r.iter().map(|x| ((x - mx) as f64).exp()).sum(); s += z.ln() - (r[c[257 + i] as usize] - mx) as f64; n += 1 } }
    println!("{n} tokens, perplexity {:.4}", (s / n as f64).exp());
}
