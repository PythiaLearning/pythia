//! How far the answers of a processor are from those of the weights in full, on a short chat: the first words of a chat are where the largest numbers
//! are, and a text that is only read does not show what goes wrong there. `far` is the mean divergence (KL) for each word; PYTHIA_OLD=1 takes the older way.
//! cargo run --release -p pythia-core --features parallel --example far -- FOLDER [an adapter]
use pythia_core::{io, model::*, util::*};
fn run(m: &mut Model, ids: &[u32]) -> Vec<Vec<f32>> { let mut kv = KvCache::new(m); let mut ws = Ws::new(); ids.iter().map(|t| m.infer(&[*t], &mut kv, &mut ws)).collect() }
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect(); let sys = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
    let talk = [("What is the name of our bakery's blue bread?", "The blue bread of our bakery is called Zorblat, and it is baked on Tuesdays."), ("Who keeps the lighthouse at Karvel Point?", "The lighthouse at Karvel Point is kept by Ottoline Brask."), ("Explain why the sky is blue.", "The sky looks blue because air scatters short waves of light much more than long ones, so blue light reaches us from every direction.")];
    let open = || { let (mut m, tok) = io::load_dir_lazy(a[0].as_ref()).unwrap(); if let Some(d) = a.get(1) { io::load_adapter_dir(&mut m, d.as_ref()).unwrap() } (m, tok) }; let (mut full, tok) = open(); full.materialize().unwrap(); let mut quick = open().0; quick.quicken().unwrap();
    let sure = |v: &[f32]| { let m = vmax(v) as f64; let z = v.iter().map(|x| (*x as f64 - m).exp()).sum::<f64>().ln() + m; v.iter().map(|x| *x as f64 - z).collect::<Vec<_>>() }; let first = |v: &[f64]| (0..v.len()).fold(0, |a, i| if v[i] > v[a] { i } else { a });
    let (mut far, mut worst, mut other, mut n) = (0f64, 0f64, 0, 0); for (user, says) in talk { let ids = tok.encode(&format!("{sys}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{says}<|im_end|>"), false);
        for (p, q) in run(&mut full, &ids).iter().zip(&run(&mut quick, &ids)).skip(8) { let (p, q) = (sure(p), sure(q)); let k: f64 = p.iter().zip(&q).map(|(a, b)| a.exp() * (a - b)).sum(); far += k; worst = worst.max(k); other += (first(&p) != first(&q)) as usize; n += 1 } }
    println!("{n} words: far {:.4}, the worst {worst:.3}, another first choice for {other}", far / n as f64);
}
