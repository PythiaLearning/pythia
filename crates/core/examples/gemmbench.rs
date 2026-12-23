use pythia_core::gemm;
use std::time::Instant;
fn main() {
    let shapes = [("fwd q/o  NT", 1024, 576, 576, 1), ("fwd up   NT", 1024, 1536, 576, 1), ("bwd down NN", 1024, 1536, 576, 0), ("head     NT", 256, 49152, 576, 1), ("head bwd NN", 256, 576, 49152, 0)];
    for (name, m, n, k, nt) in shapes {
        let a = vec![0.5f32; m * k]; let b = vec![0.25f32; k * n]; let mut c = vec![0f32; m * n];
        let (brs, bcs) = if nt == 1 { (1, k) } else { (n, 1) };
        let mut best = f64::MAX;
        for _ in 0..4 { let t = Instant::now(); gemm::gemm(m, n, k, &a, k, 1, &b, brs, bcs, &mut c, n, false, 1.0); best = best.min(t.elapsed().as_secs_f64()); }
        println!("{name} {m}x{n}x{k}: {:.0} GFLOPS", 2.0 * (m * n * k) as f64 / best / 1e9);
    }
}
