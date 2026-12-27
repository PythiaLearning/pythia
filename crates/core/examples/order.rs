//! Which order of the cards is fair, and which ten questions? Plays the game as a careful player would, for several orders.
use pythia_core::{io, model::*, trick::Trick, util::Rng};
fn main() {
    let a: Vec<String> = std::env::args().collect(); let (mut m, tok) = io::load_dir(std::path::Path::new(&a[1])).unwrap(); let mut ws = Ws::new(); let mut t = Trick::new(&mut m, &tok, 1).unwrap();
    let data: serde_json::Value = serde_json::from_str(&std::fs::read_to_string("learn/teach-me/cards.json").unwrap()).unwrap(); let ns = [14usize, 22, 30];
    for d in data.as_array().unwrap().iter().filter(|d| a.len() < 3 || d["id"] == a[2].as_str()) {
        let l = |k: &str| d[k].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>(); let (y, n, ty, tn) = (l("yes"), l("no"), l("ty"), l("tn"));
        for seed in 0..a.get(3).and_then(|x| x.parse().ok()).unwrap_or(6u64) {
            let mut r = Rng::new(seed + 1); let mut mix = |v: &[String]| { let mut v = v.to_vec(); for i in (1..v.len()).rev() { let j = r.below(i + 1); v.swap(i, j) } v }; let (sy, sn) = (mix(&y), mix(&n)); let mut deck = vec![];
            for i in (0..sy.len()).step_by(2) { let mut four: Vec<(String, bool)> = sy[i..(i + 2).min(sy.len())].iter().map(|x| (x.clone(), true)).chain(sn[i..(i + 2).min(sn.len())].iter().map(|x| (x.clone(), false))).collect(); for k in (1..four.len()).rev() { let j = r.below(k + 1); four.swap(k, j) } deck.extend(four) }
            let mut p = vec![]; for k in ns { t.begin(&mut m, &tok, &deck[..k], &mut ws); while !t.done() { t.step(&mut m, &mut ws); } p.push(ty.iter().map(|q| (q, true)).chain(tn.iter().map(|q| (q, false))).map(|(q, y)| { let p = t.answer(&mut m, &tok, q, &mut ws); if y { p } else { 1.0 - p } }).collect::<Vec<f32>>()) }
            println!("{}", serde_json::json!({"id": d["id"], "seed": seed, "deck": deck, "p": p}));
        }
    }
}
