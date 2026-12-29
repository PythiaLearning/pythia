//! How often the answer is in what would be given to the model: `recall dev-v1.1.json [articles joined] [questions]`
use pythia_read::{find::{Library, Taste}, Block, Doc, Page, Unit};
fn main() {
    let a: Vec<String> = std::env::args().collect(); let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&a[1]).unwrap()).unwrap(); let join: usize = a.get(2).map_or(1, |x| x.parse().unwrap()); let most: usize = a.get(3).map_or(100_000, |x| x.parse().unwrap());
    let arts = v["data"].as_array().unwrap(); let clean = |s: &str| s.split_whitespace().collect::<Vec<_>>().join(" "); let mut t = Taste::default(); for x in a.iter().skip(4) { let (k, n) = x.split_once('=').unwrap(); let n: f32 = n.parse().unwrap(); match k { "k" => t.k = n, "b" => t.b = n, "head" => t.head = n, "exact" => t.exact = n, "piece" => t.piece = n, "near" => t.near = n, "dull" => t.dull = n, _ => panic!() } }
    let budgets = [600usize, 1200, 3000]; let (mut n, mut hit, mut words, mut first, mut time) = (0, [0; 3], 0, 0, 0f64); let step = (arts.iter().flat_map(|a| a["paragraphs"].as_array().unwrap()).map(|p| p["qas"].as_array().unwrap().len()).sum::<usize>() / most).max(1); let mut k = 0;
    for g in arts.chunks(join) {
        let blocks: Vec<Block> = g.iter().flat_map(|a| std::iter::once(Block { head: 1, table: false, text: a["title"].as_str().unwrap_or("").replace('_', " ") }).chain(a["paragraphs"].as_array().unwrap().iter().map(|p| Block { head: 0, table: false, text: clean(p["context"].as_str().unwrap()) }))).collect();
        let d = Doc { name: "doc".into(), unit: Unit::None, pages: vec![Page { name: String::new(), blocks }], note: String::new() }; words += d.words(); let l = Library::with(&[d], t); let flat: Vec<String> = l.all.iter().map(|p| clean(&p.text)).collect(); let cost: Vec<usize> = flat.iter().map(|t| t.split(' ').count() * 135 / 100 + 12).collect();
        for p in g.iter().flat_map(|a| a["paragraphs"].as_array().unwrap()) { let c: Vec<char> = p["context"].as_str().unwrap().chars().collect(); for q in p["qas"].as_array().unwrap() {
            if q["is_impossible"] == true { continue } k += 1; if k % step != 0 { continue } let Some(a) = q["answers"].as_array().and_then(|a| a.first()) else { continue }; let s = a["answer_start"].as_u64().unwrap() as usize; let e = s + a["text"].as_str().unwrap().chars().count(); let near: String = c[s.saturating_sub(12)..(e + 12).min(c.len())].iter().collect(); let near = clean(&near);
            let t0 = std::time::Instant::now(); let best = l.best(q["question"].as_str().unwrap(), ""); time += t0.elapsed().as_secs_f64(); n += 1; for (i, b) in budgets.iter().enumerate() { let mut left = *b; for (r, (p, _)) in best.iter().enumerate() { if cost[*p] > left { break } left -= cost[*p]; if flat[*p].contains(&near) { hit[i] += 1; if i == 0 && r == 0 { first += 1 } break } } }
        } }
    }
    println!("{} questions, documents of about {} words: first {:.1}%, in 600: {:.1}%, 1200: {:.1}%, 3000: {:.1}%, {:.2} ms each", n, words * join / arts.len(), 100.0 * first as f32 / n as f32, 100.0 * hit[0] as f32 / n as f32, 100.0 * hit[1] as f32 / n as f32, 100.0 * hit[2] as f32 / n as f32, time * 1000.0 / n as f64);
}
