//! How fast a model folder reads and answers on this processor, on made-up tokens, the way llama-bench measures it.
//! cargo run --release -p pythia-core --features parallel --example speed -- FOLDER [prompt 512] [answer 32] [rounds 3]
use pythia_core::{generate::{argmax, READ}, io, model::*, util::Rng};
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect(); let n = |i: usize, d: usize| a.get(i).and_then(|x| x.parse().ok()).unwrap_or(d); let (p, g, rounds) = (n(1, 512), n(2, 32), n(3, 3));
    let t = Instant::now(); let (mut m, _) = io::load_dir_lazy(a[0].as_ref()).unwrap(); m.quicken().unwrap(); println!("open {:.2} s, in place: {}, kind {:?}, {} threads", t.elapsed().as_secs_f64(), m.is_big(), pythia_core::block::kind(), std::thread::available_parallelism().unwrap());
    let mut r = Rng::new(7); let ids: Vec<u32> = (0..p).map(|_| r.below(m.cfg.vocab) as u32).collect(); let mut ws = Ws::new();
    for _ in 0..rounds {
        let mut kv = KvCache::new(&m); let t = Instant::now(); let mut lg = vec![]; for c in ids.chunks(READ) { lg = m.infer(c, &mut kv, &mut ws) } let read = t.elapsed().as_secs_f64(); let rep = |w: &str, all: f64| { let v: Vec<f64> = pythia_core::big::T.iter().map(|x| x.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e9).collect(); println!("  {w}: qkv {:.1}% attn {:.1}% o {:.1}% route {:.1}% up {:.1}% act {:.1}% down {:.1}% head {:.1}% rest {:.1}%", v[0]/all*100., v[1]/all*100., v[2]/all*100., v[3]/all*100., v[4]/all*100., v[5]/all*100., v[6]/all*100., v[7]/all*100., 100. - v.iter().sum::<f64>()/all*100.) }; rep("prompt", read);
        let t = Instant::now(); for _ in 0..g { let x = argmax(&lg) as u32; lg = m.infer(&[x], &mut kv, &mut ws) } let gen = t.elapsed().as_secs_f64(); rep("answer", gen); println!("prompt {:.1} tokens/s   answer {:.2} tokens/s", p as f64 / read, g as f64 / t.elapsed().as_secs_f64());
    }
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") { for l in s.lines().filter(|l| l.starts_with("VmHWM") || l.starts_with("RssAnon")) { println!("{l}") } }
}
