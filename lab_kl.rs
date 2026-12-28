// how far each way of keeping the conversation is from keeping it in full: mean KL divergence over the second half of pieces of a text
use pythia_core::{big::*, io, model::*, util::*}; use std::sync::atomic::Ordering::Relaxed;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect(); let (mut m, tok) = io::load_dir_lazy(a[0].as_ref()).unwrap(); m.quicken().unwrap(); let ids = tok.encode(&std::fs::read_to_string(&a[1]).unwrap(), false); let v = m.cfg.vocab; let k: usize = a[2].parse().unwrap(); let len: usize = a[3].parse().unwrap(); let last = 256;
    let ways: Vec<[usize; 3]> = vec![[0, 0, 0], [3, 3, 0], [1, 1, 1], [1, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 2, 2], [2, 2, 0], [2, 1, 2], [4, 4, 4], [9, 9, 9]]; let mut kl = vec![0f64; ways.len()]; let mut nll = vec![0f64; ways.len()]; let mut n = 0;
    for c in ids.chunks_exact(len).take(k) { let mut full: Vec<f32> = vec![]; for (w, way) in ways.iter().enumerate() { for i in 0..3 { M[i].store(way[i], Relaxed) } let mut lg = m.infer_last(c, &mut KvCache::new(&m), last);
        for (i, r) in lg.chunks_exact_mut(v).enumerate() { let mx = vmax(r); let z = (exp_sub_sum(&mut r.to_vec(), mx) as f64).ln(); for x in r.iter_mut() { *x = (*x - mx) - z as f32 } if i + 1 < last { nll[w] -= r[c[len - last + i + 1] as usize] as f64 } if w > 0 { kl[w] += full[i * v..i * v + v].iter().zip(r.iter()).map(|(a, b)| (a.exp() * (a - b)) as f64).sum::<f64>() } }
        if w == 0 { full = lg } } n += last }
    let f: Vec<u64> = FEW.iter().map(|x| x.load(Relaxed)).collect(); println!("shares above 1e-7, 1e-6, 1e-5, 1e-4, 1e-3: {:?}", f[1..].iter().map(|x| (*x as f64 / f[0] as f64 * 1000.0).round() / 10.0).collect::<Vec<_>>());
    for (w, way) in ways.iter().enumerate() { println!("KV {way:?}: KL {:.5}  perplexity {:.3}", kl[w] / n as f64, (nll[w] / (n - k) as f64).exp()) }
}
