use pythia_core::{gemm, util::Rng};
#[test]
fn all_layouts_match_reference() {
    let mut r = Rng::new(3);
    for &(m, n, k) in &[(1, 1, 1), (5, 7, 3), (12, 32, 256), (13, 33, 257), (100, 70, 300), (300, 1600, 520), (64, 4096, 576), (16, 576, 1024), (1024, 16, 576)] {
        for layout in 0..3 {
            let a: Vec<f32> = (0..m * k).map(|_| r.normal() as f32).collect(); let b: Vec<f32> = (0..k * n).map(|_| r.normal() as f32).collect();
            // 0: NN, 1: NT (b stored n x k), 2: TN (a stored k x m)
            let (ars, acs) = if layout == 2 { (1, m) } else { (k, 1) }; let (brs, bcs) = if layout == 1 { (1, k) } else { (n, 1) };
            for acc in [false, true] {
                let mut c1: Vec<f32> = (0..m * n).map(|i| (i % 7) as f32).collect(); let mut c2 = c1.clone();
                gemm::gemm(m, n, k, &a, ars, acs, &b, brs, bcs, &mut c1, n, acc, 0.7);
                let mut want = c2.clone(); if !acc { want.fill(0.0) }
                for i in 0..m { for j in 0..n { let mut s = 0f64; for p in 0..k { s += a[i * ars + p * acs] as f64 * b[p * brs + j * bcs] as f64 } want[i * n + j] += 0.7 * s as f32 } }
                gemm::gemm_ref(m, n, k, &a, ars, acs, &b, brs, bcs, &mut c2, n, acc, 0.7);
                let err = |x: &[f32]| x.iter().zip(&want).map(|(p, q)| (p - q).abs() / (1.0 + q.abs())).fold(0f32, f32::max);
                assert!(err(&c1) < 1e-4, "gemm {m}x{n}x{k} layout {layout} acc {acc}: {}", err(&c1));
                assert!(err(&c2) < 1e-4, "gemm_ref {m}x{n}x{k} layout {layout} acc {acc}: {}", err(&c2));
            }
        }
    }
}
