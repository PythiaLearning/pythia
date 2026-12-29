use pythia_core::{io, model::*, util::*};
fn run(m: &mut Model, ids: &[u32]) -> Vec<Vec<f32>> { let mut kv = KvCache::new(m); let mut ws = Ws::new(); ids.iter().map(|t| m.infer(&[*t], &mut kv, &mut ws)).collect() }
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect(); let sys = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
    let talk = [("What is the name of our bakery's blue bread?", "The blue bread of our bakery is called Zorblat, and it is baked on Tuesdays."), ("Who keeps the lighthouse at Karvel Point?", "The lighthouse at Karvel Point is kept by Ottoline Brask."), ("Explain why the sky is blue.", "The sky looks blue because air scatters short waves of light much more than long ones, so blue light reaches us from every direction.")];
    let (mut full, tok) = io::load_dir_lazy(a[0].as_ref()).unwrap(); let (mut q, _) = io::load_dir_lazy(a[0].as_ref()).unwrap(); for m in [&mut full, &mut q] { if let Some(d) = a.get(1) { io::load_adapter_dir(m, d.as_ref()).unwrap() } } full.materialize().unwrap(); q.quicken().unwrap();
    let (mut kl, mut top, mut n, mut worst) = (0f64, 0, 0, 0f64); for (u, b) in talk { let ids = tok.encode(&format!("{sys}<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{b}<|im_end|>"), false); let (p, r) = (run(&mut full, &ids), run(&mut q, &ids));
        for (p, r) in p.iter().zip(&r).skip(8) { let s = |v: &[f32]| { let m = vmax(v) as f64; let z: f64 = v.iter().map(|x| (*x as f64 - m).exp()).sum::<f64>().ln() + m; v.iter().map(|x| *x as f64 - z).collect::<Vec<_>>() }; let (lp, lq) = (s(p), s(r)); let k: f64 = lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum(); kl += k; worst = worst.max(k); n += 1; let am = |v: &[f64]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0; top += (am(&lp) != am(&lq)) as usize } }
    println!("{n} tokens: far {:.4}, worst {:.3}, another first choice {top}", kl / n as f64, worst);
}
