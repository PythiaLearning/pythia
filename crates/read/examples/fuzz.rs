//! Break files on purpose and open them: `fuzz FOLDER [ROUNDS]`. It says which ones panic, and which ones take long.
use std::time::Instant;
fn main() {
    let a: Vec<String> = std::env::args().collect(); let rounds: u64 = a.get(2).map_or(3, |n| n.parse().unwrap()); let mut fs: Vec<_> = std::fs::read_dir(&a[1]).unwrap().flatten().map(|e| e.path()).filter(|p| p.is_file() && p.metadata().unwrap().len() < 3_000_000).collect(); fs.sort();
    std::panic::set_hook(Box::new(|i| println!("PANIC {}", i))); let (mut n, mut r) = (0u64, 0x9e3779b97f4a7c15u64); let mut rnd = move || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r };
    for f in &fs { let b = std::fs::read(f).unwrap(); let name = f.file_name().unwrap().to_string_lossy().to_string(); for k in 0..rounds {
        let mut v = b.clone(); if v.is_empty() { continue } for _ in 0..1 + rnd() % 30 { let i = (rnd() % v.len() as u64) as usize; match rnd() % 5 { 0 => v[i] = rnd() as u8, 1 => v[i] ^= 1 << (rnd() % 8), 2 => { let j = (i + (rnd() % 200) as usize).min(v.len()); let c = v[i..j].to_vec(); let at = (rnd() % v.len() as u64) as usize; v.splice(at..at, c); } 3 => { let j = (i + (rnd() % 50) as usize).min(v.len()); v.drain(i..j); if v.is_empty() { v.push(0) } } _ => { let d = b"0123456789"[(rnd() % 10) as usize]; if v[i].is_ascii_digit() { v[i] = d } } } } if k % 7 == 6 { let n = (rnd() % v.len() as u64) as usize; v.truncate(n) }
        let t = Instant::now(); let r = pythia_read::read(&name, v.clone()); let s = t.elapsed().as_secs_f32(); n += 1; if s > 3.0 { std::fs::write(std::env::temp_dir().join(format!("slow-{k}-{name}")), &v).ok(); println!("SLOW {name} round {k}: {s:.1} s, {}", r.map(|d| d.words().to_string()).unwrap_or_else(|e| e)) }
    } }
    println!("{n} broken files opened");
}
