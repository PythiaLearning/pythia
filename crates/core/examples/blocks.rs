//! How fast each kernel of `block.rs` goes on one core, in billions of weights a second: a matrix that fits in the cache and one that
//! does not, for one vector and for a crowd.  cargo run --release -p pythia-core --features parallel --example blocks
use pythia_core::{block::*, util::Rng};
use std::time::Instant;
fn main() {
    let mut r = Rng::new(1); let nb = 8; let cols = nb * S;
    println!("{:<8}{:<6}{:>12}{:>12}{:>12}{:>12}{:>12}", "", "", "1, cache", "1, memory", "4, cache", "16, cache", "64, cache");
    for f in [Fmt::Q4K, Fmt::Q5K, Fmt::Q6K] { for k in kinds() {
        print!("{:<8}{:<6}", format!("{k:?}"), format!("{f:?}"));
        for (n, rows) in [(1usize, 256usize), (1, 131072), (4, 256), (16, 256), (64, 256)] {
            let mut b: Vec<u8> = vec![0; rows * nb * f.bytes()]; for c in b.chunks_exact_mut(8) { c.copy_from_slice(&r.next().to_le_bytes()) } for c in b.chunks_exact_mut(f.bytes()) { let e = c.len(); let at = if f == Fmt::Q6K { e - 2 } else { 0 }; c[at..at + 2].copy_from_slice(&[0, 0x10]); if at == 0 { c[2..4].copy_from_slice(&[0, 0x10]) } }
            let m = Mat::new(f, rows, cols, &b); let v: Vec<f32> = (0..n * cols).map(|_| r.normal() as f32).collect(); let mut x = X::default(); x.set(k, &v, n, cols); let who: Vec<u32> = (0..n as u32).collect(); let mut y = vec![0f32; n * rows];
            m.mul(k, 0, rows, &x, &who, &mut y, rows); let mut best = f64::MAX; let t0 = Instant::now(); while t0.elapsed().as_secs_f64() < 0.4 { let t = Instant::now(); m.mul(k, 0, rows, &x, &who, &mut y, rows); best = best.min(t.elapsed().as_secs_f64()) }
            print!("{:>12.1}", (n * rows * cols) as f64 / best / 1e9);
        }
        println!();
    } }
}
