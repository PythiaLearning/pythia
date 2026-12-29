//! How fast a model folder reads and answers on this processor, on made-up tokens (in the answer too: its own would turn in circles over the same experts), the way llama-bench measures it.
//! cargo run --release -p pythia-core --features parallel --example speed -- FOLDER [prompt 512] [answer 32] [rounds 3] [a text to read instead, or -] [an adapter]
use pythia_core::{generate::{argmax, READ_BIG}, io, model::*, util::Rng};
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect(); let n = |i: usize, d: usize| a.get(i).and_then(|x| x.parse().ok()).unwrap_or(d); let (p, g, rounds) = (n(1, 512), n(2, 32), n(3, 3));
    let t = Instant::now(); let (mut m, tok) = io::load_dir_lazy(a[0].as_ref()).unwrap(); if let Some(d) = a.get(5) { io::load_adapter_dir(&mut m, d.as_ref()).unwrap() } m.quicken().unwrap(); println!("open {:.2} s, in place: {}, kind {:?}, {} threads", t.elapsed().as_secs_f64(), m.is_big(), pythia_core::block::kind(), std::thread::available_parallelism().unwrap());
    let mut r = Rng::new(7); let ids: Vec<u32> = match a.get(4).filter(|x| *x != "-") { Some(f) => { let v = tok.encode(&std::fs::read_to_string(f).unwrap(), false); v[..p.min(v.len())].to_vec() } None => (0..p).map(|_| r.below(m.cfg.vocab) as u32).collect() }; let p = ids.len(); let mut ws = Ws::new();
    for _ in 0..rounds {
        let mut kv = KvCache::new(&m); let t = Instant::now(); let mut lg = vec![]; for c in ids.chunks(std::env::var("READ").ok().and_then(|x| x.parse().ok()).unwrap_or(READ_BIG)) { lg = m.infer(c, &mut kv, &mut ws) } let read = t.elapsed().as_secs_f64();
        let mut each = vec![]; for _ in 0..g { let t = Instant::now(); let next = argmax(&lg) as u32; let x = if a.get(4).is_some_and(|x| x != "-") { next } else { r.below(m.cfg.vocab) as u32 }; lg = m.infer(&[x], &mut kv, &mut ws); each.push(t.elapsed().as_secs_f64()) } let all: f64 = each.iter().sum(); each.sort_by(f64::total_cmp);
        println!("prompt {:.1} tokens/s   answer {:.2} tokens/s, the quickest tenth {:.2}", p as f64 / read, g as f64 / all, 1.0 / each[g / 10]);
    }
    if let Some((a, b, h, r)) = m.shelf() { println!("at hand {a} experts of {b}, {h} times there, {r} times read") }
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") { for l in s.lines().filter(|l| l.starts_with("VmHWM") || l.starts_with("RssAnon")) { println!("{l}") } }
}
