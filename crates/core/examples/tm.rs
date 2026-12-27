//! Plays Teach Me many times, with many decks, to see what a model of the size of a web page can learn from a few answers.
//!     M=<model folder> K=<layers that learn> N=12,24 S=<decks> T=<trick> cargo run --release --example tm -- <steps> <lr>
use pythia_core::{io, model::*, trick::Trick, util::Rng};
fn main() {
    let a: Vec<String> = std::env::args().collect(); let e = |k: &str, d: &str| std::env::var(k).unwrap_or(d.into()); let num = |s: String| s.parse::<usize>().unwrap();
    let (mut m, tok) = io::load_dir(std::path::Path::new(&e("M", "learn/base-3m"))).unwrap(); let mut ws = Ws::new(); let mut t = Trick::new(&mut m, &tok, num(e("K", "1"))).unwrap();
    if let Some(s) = a.get(1) { t.steps = s.parse().unwrap() } if let Some(l) = a.get(2) { t.lr = l.parse().unwrap() }
    let data: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(e("D", "learn/teach-me/cards.json")).unwrap()).unwrap();
    for d in data.as_array().unwrap().iter().filter(|d| e("T", "").is_empty() || d["id"] == e("T", "").as_str()) {
        let l = |k: &str, y: bool| d[k].as_array().unwrap().iter().map(|x| (x.as_str().unwrap().to_string(), y)).collect::<Vec<_>>();
        let cards = [l("yes", true), l("no", false)].concat(); let test = [l("ty", true), l("tn", false)].concat();
        let cold: usize = test.iter().filter(|(q, y)| (t.answer(&mut m, &tok, q, &mut ws) > 0.5) == *y).count();
        for n in e("N", "12,24").split(',').map(|x| x.parse::<usize>().unwrap()) {
            for wrong in [0, n / 6] {
                let (mut right, mut points, mut secs) = (vec![], vec![], 0.0);
                for seed in 0..num(e("S", "4")) as u64 {
                    let mut rng = Rng::new(seed + 11); let mut deck = cards.clone(); for i in (1..deck.len()).rev() { let j = rng.below(i + 1); deck.swap(i, j) } deck.truncate(n); for k in 0..wrong { deck[k * 5].1 ^= true }
                    let t0 = std::time::Instant::now(); t.begin(&mut m, &tok, &deck, &mut ws); while !t.done() { t.step(&mut m, &mut ws); } secs += t0.elapsed().as_secs_f32();
                    let p: Vec<f32> = test.iter().map(|(q, y)| { let p = t.answer(&mut m, &tok, q, &mut ws); if *y { p } else { 1.0 - p } }).collect(); right.push(p.iter().filter(|x| **x > 0.5).count()); points.push((p.iter().sum::<f32>() * 50.0) as i32); t.reset(&mut m);
                }
                println!("{:5} {n:2} answers, {wrong} wrong: {right:?} right of {} (untaught {cold}), points {points:?}, {:.1}s", d["id"].as_str().unwrap(), test.len(), secs / right.len() as f32);
            }
        }
    }
}
