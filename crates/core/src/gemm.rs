//! C (m x n, row stride ldc) = [C +] alpha * A * B, with A(i,p)=a[i*ars+p*acs], B(p,j)=b[p*brs+j*bcs].
//! Natively (feature `parallel`) this uses the `gemm` crate; otherwise a packed micro-kernel
//! that LLVM vectorizes for SSE/AVX and WebAssembly SIMD.

#[inline]
fn check(m: usize, n: usize, k: usize, a: &[f32], ars: usize, acs: usize, b: &[f32], brs: usize, bcs: usize, c: &[f32], ldc: usize) {
    assert!((m - 1) * ars + (k - 1) * acs < a.len(), "gemm: A too small");
    assert!((k - 1) * brs + (n - 1) * bcs < b.len(), "gemm: B too small");
    assert!((m - 1) * ldc + n <= c.len(), "gemm: C too small");
}

/// Multithreaded when large.
pub fn gemm(m: usize, n: usize, k: usize, a: &[f32], ars: usize, acs: usize, b: &[f32], brs: usize, bcs: usize, c: &mut [f32], ldc: usize, acc: bool, alpha: f32) {
    gemm_x(m, n, k, a, ars, acs, b, brs, bcs, c, ldc, acc, alpha, true)
}
/// Single-threaded (for use inside parallel loops).
pub fn gemm_st(m: usize, n: usize, k: usize, a: &[f32], ars: usize, acs: usize, b: &[f32], brs: usize, bcs: usize, c: &mut [f32], ldc: usize, acc: bool, alpha: f32) {
    gemm_x(m, n, k, a, ars, acs, b, brs, bcs, c, ldc, acc, alpha, false)
}

#[allow(unused_variables)]
fn gemm_x(m: usize, n: usize, k: usize, a: &[f32], ars: usize, acs: usize, b: &[f32], brs: usize, bcs: usize, c: &mut [f32], ldc: usize, acc: bool, alpha: f32, par: bool) {
    if m == 0 || n == 0 { return; }
    if k == 0 { if !acc { for i in 0..m { c[i * ldc..i * ldc + n].fill(0.0) } } return; }
    check(m, n, k, a, ars, acs, b, brs, bcs, c, ldc);
    #[cfg(all(target_arch = "x86_64", feature = "parallel"))]
    {
        if avx512::available() && m >= 12 && n >= 64 && k >= 32 && m * n * k >= (1 << 16) { avx512::gemm(m, n, k, a, ars, acs, b, brs, bcs, c, ldc, acc, alpha, par && m * n * k >= (1 << 18)); return; }
    }
    #[cfg(feature = "parallel")]
    {
        let p = if par && m * n * k >= (1 << 18) { gemm::Parallelism::Rayon(0) } else { gemm::Parallelism::None };
        unsafe {
            gemm::gemm(m, n, k, c.as_mut_ptr(), 1, ldc as isize, acc, a.as_ptr(), acs as isize, ars as isize,
                b.as_ptr(), bcs as isize, brs as isize, 1.0f32, alpha, false, false, false, p);
        }
        return;
    }
    // WebAssembly with threads: split the larger side of C across the Web Workers
    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    {
        let h = crate::util::pool::helpers();
        if par && h > 0 && m * n * k >= (1 << 18) {
            let rows = m >= n; let (len, unit) = if rows { (m, MR) } else { (n, NR) };
            let chunks = (2 * (h + 1)).min((len + unit - 1) / unit).max(1);
            let cs = ((len + chunks - 1) / chunks + unit - 1) / unit * unit;
            let pc = crate::util::SPtr(c.as_mut_ptr());
            let job = |ci: usize| {
                let (s0, s1) = (ci * cs, ((ci + 1) * cs).min(len)); if s0 >= s1 { return }
                unsafe {
                    if rows { gemm_ref(s1 - s0, n, k, &a[s0 * ars..], ars, acs, b, brs, bcs, pc.slice(s0 * ldc, (s1 - s0 - 1) * ldc + n), ldc, acc, alpha) }
                    else { gemm_ref(m, s1 - s0, k, a, ars, acs, &b[s0 * bcs..], brs, bcs, pc.slice(s0, (m - 1) * ldc + s1 - s0), ldc, acc, alpha) }
                }
            };
            if crate::util::pool::run(chunks, &job) { return; }
        }
    }
    #[allow(unreachable_code)]
    gemm_ref(m, n, k, a, ars, acs, b, brs, bcs, c, ldc, acc, alpha)
}

const MR: usize = 4;
const NR: usize = 8;
const KC: usize = 256;
const NC: usize = 512;

thread_local! {
    static PACK: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = std::cell::RefCell::new((Vec::new(), Vec::new()));
}

/// Portable packed GEMM.
pub fn gemm_ref(m: usize, n: usize, k: usize, a: &[f32], ars: usize, acs: usize, b: &[f32], brs: usize, bcs: usize, c: &mut [f32], ldc: usize, acc: bool, alpha: f32) {
    if m == 0 || n == 0 { return; }
    if !acc { for i in 0..m { c[i * ldc..i * ldc + n].fill(0.0) } }
    if k == 0 { return; }
    check(m, n, k, a, ars, acs, b, brs, bcs, c, ldc);
    PACK.with(|pk| {
        let mut pk = pk.borrow_mut();
        let (ap, bp) = &mut *pk;
        let mp = (m + MR - 1) / MR;
        if ap.len() < mp * MR * KC { ap.resize(mp * MR * KC, 0.0) }
        if bp.len() < KC * NC { bp.resize(KC * NC, 0.0) }
        let mut pc = 0;
        while pc < k {
            let kc = (k - pc).min(KC);
            // pack A: panel ip holds rows ip*MR.., layout [p][r]
            for ip in 0..mp {
                let base = ip * MR * kc;
                for r in 0..MR {
                    let i = ip * MR + r;
                    if i < m {
                        let row = &a[i * ars..];
                        for p in 0..kc { ap[base + p * MR + r] = row[(pc + p) * acs] * alpha; }
                    } else { for p in 0..kc { ap[base + p * MR + r] = 0.0; } }
                }
            }
            let mut jc = 0;
            while jc < n {
                let nc = (n - jc).min(NC);
                let np = (nc + NR - 1) / NR;
                for jp in 0..np {
                    let base = jp * NR * kc;
                    for cc in 0..NR {
                        let j = jc + jp * NR + cc;
                        if j < jc + nc {
                            for p in 0..kc { bp[base + p * NR + cc] = b[(pc + p) * brs + j * bcs]; }
                        } else { for p in 0..kc { bp[base + p * NR + cc] = 0.0; } }
                    }
                }
                for ip in 0..mp {
                    let a_ = &ap[ip * MR * kc..(ip + 1) * MR * kc];
                    for jp in 0..np {
                        let b_ = &bp[jp * NR * kc..(jp + 1) * NR * kc];
                        let mut t = [[0f32; NR]; MR];
                        for p in 0..kc {
                            let bv: &[f32; NR] = b_[p * NR..p * NR + NR].try_into().unwrap();
                            let av: &[f32; MR] = a_[p * MR..p * MR + MR].try_into().unwrap();
                            for r in 0..MR { for q in 0..NR { t[r][q] += av[r] * bv[q]; } }
                        }
                        for r in 0..MR {
                            let i = ip * MR + r; if i >= m { break; }
                            let j0 = jc + jp * NR; let w = (jc + nc - j0).min(NR);
                            let row = &mut c[i * ldc + j0..i * ldc + j0 + w];
                            for q in 0..w { row[q] += t[r][q]; }
                        }
                    }
                }
                jc += nc;
            }
            pc += kc;
        }
    });
}

/// AVX-512 packed GEMM (12x32 micro-kernel). Opt-in with PYTHIA_AVX512=1: on the CPUs measured so far
/// it is on par with the `gemm` crate, so the default stays on the crate.
#[cfg(all(target_arch = "x86_64", feature = "parallel"))]
pub mod avx512 {
    use crate::util::{pfor, SPtr};
    use std::arch::x86_64::*;
    const MR: usize = 12;
    const NR: usize = 32;
    const KC: usize = 256;
    const NC: usize = 1536;
    const MC: usize = MR * 8;

    pub fn available() -> bool {
        use std::sync::OnceLock;
        static A: OnceLock<bool> = OnceLock::new();
        *A.get_or_init(|| std::env::var("PYTHIA_AVX512").is_ok() && is_x86_feature_detected!("avx512f"))
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn kernel(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, first: bool) {
        let mut r = [[_mm512_setzero_ps(); 2]; MR];
        let (mut ap, mut bp) = (a, b);
        for _ in 0..kc {
            let b0 = _mm512_loadu_ps(bp); let b1 = _mm512_loadu_ps(bp.add(16));
            for i in 0..MR { let av = _mm512_set1_ps(*ap.add(i)); r[i][0] = _mm512_fmadd_ps(av, b0, r[i][0]); r[i][1] = _mm512_fmadd_ps(av, b1, r[i][1]); }
            ap = ap.add(MR); bp = bp.add(NR);
        }
        for i in 0..MR {
            let cp = c.add(i * ldc);
            if first { _mm512_storeu_ps(cp, r[i][0]); _mm512_storeu_ps(cp.add(16), r[i][1]); }
            else { _mm512_storeu_ps(cp, _mm512_add_ps(_mm512_loadu_ps(cp), r[i][0])); _mm512_storeu_ps(cp.add(16), _mm512_add_ps(_mm512_loadu_ps(cp.add(16)), r[i][1])); }
        }
    }

    thread_local! { static AP: std::cell::RefCell<Vec<f32>> = std::cell::RefCell::new(Vec::new()); static BP: std::cell::RefCell<Vec<f32>> = std::cell::RefCell::new(Vec::new()); }
    fn threads() -> usize { rayon::current_num_threads().max(1) }

    /// Same contract as `gemm::gemm`. Caller checked bounds and that m, n, k > 0.
    pub fn gemm(m: usize, n: usize, k: usize, a: &[f32], ars: usize, acs: usize, b: &[f32], brs: usize, bcs: usize, c: &mut [f32], ldc: usize, acc: bool, alpha: f32, par: bool) {
        BP.with(|bpc| {
        let mut bpg = bpc.borrow_mut(); let need = KC * ((NC.min(n) + NR - 1) / NR * NR); if bpg.len() < need { bpg.resize(need, 0.0) }
        let bp = &mut *bpg;
        let nt = if par { threads() } else { 1 };
        // row block size: enough tasks to keep every thread busy, but blocks big enough to amortize packing
        let mc = if nt > 1 { (((m + 2 * nt - 1) / (2 * nt) + MR - 1) / MR * MR).clamp(MR, MC * 2) } else { MC * 2 };
        let pc_ = SPtr(c.as_mut_ptr());
        let mut jc = 0;
        while jc < n {
            let nc = (n - jc).min(NC); let np = (nc + NR - 1) / NR;
            let mut pc = 0;
            while pc < k {
                let kc = (k - pc).min(KC); let first = !acc && pc == 0;
                // pack B panels: bp[jp][p][0..32]
                {
                    let pb = SPtr(bp.as_mut_ptr());
                    let packb = |jp: usize| {
                        let dst = unsafe { pb.slice(jp * NR * kc, NR * kc) };
                        let j0 = jc + jp * NR; let w = (jc + nc - j0).min(NR);
                        if bcs == 1 { for p in 0..kc { let src = &b[(pc + p) * brs + j0..(pc + p) * brs + j0 + w]; dst[p * NR..p * NR + w].copy_from_slice(src); for q in w..NR { dst[p * NR + q] = 0.0 } } }
                        else { for q in 0..NR { if q < w { let col = (j0 + q) * bcs; for p in 0..kc { dst[p * NR + q] = b[(pc + p) * brs + col] } } else { for p in 0..kc { dst[p * NR + q] = 0.0 } } } }
                    };
                    if par && np > 1 { pfor(np, packb) } else { for jp in 0..np { packb(jp) } }
                }
                let mb = (m + mc - 1) / mc;
                // split columns too when there are few row blocks, to keep every core busy
                let jsplit = if nt > 1 { ((2 * nt + mb - 1) / mb).max(1).min(np) } else { 1 };
                let tasks = mb * jsplit; let bref = &*bp;
                let task = |t: usize| {
                    let (ib, js) = (t / jsplit, t % jsplit);
                    let (i0, mcb) = (ib * mc, (m - ib * mc).min(mc)); let mp = (mcb + MR - 1) / MR;
                    let (jp0, jp1) = (np * js / jsplit, np * (js + 1) / jsplit);
                    AP.with(|ap| {
                        let mut ap = ap.borrow_mut(); if ap.len() < mp * MR * kc { ap.resize(mp * MR * kc, 0.0) }
                        for ip in 0..mp { for p in 0..kc { for r in 0..MR { let i = i0 + ip * MR + r; ap[ip * MR * kc + p * MR + r] = if i < m { a[i * ars + (pc + p) * acs] * alpha } else { 0.0 } } } }
                        let mut tmp = [0f32; MR * NR];
                        for jp in jp0..jp1 {
                            let j0 = jc + jp * NR; let w = (jc + nc - j0).min(NR);
                            for ip in 0..mp {
                                let ii = i0 + ip * MR; let h = (m - ii).min(MR);
                                unsafe {
                                    let (aa, bb) = (ap.as_ptr().add(ip * MR * kc), bref.as_ptr().add(jp * NR * kc));
                                    if h == MR && w == NR { kernel(kc, aa, bb, pc_.p().add(ii * ldc + j0), ldc, first) }
                                    else {
                                        kernel(kc, aa, bb, tmp.as_mut_ptr(), NR, true);
                                        for r in 0..h { let row = pc_.slice(( ii + r) * ldc + j0, w); for q in 0..w { if first { row[q] = tmp[r * NR + q] } else { row[q] += tmp[r * NR + q] } } }
                                    }
                                }
                            }
                        }
                    });
                };
                if par && tasks > 1 { pfor(tasks, task) } else { for t in 0..tasks { task(t) } }
                pc += kc;
            }
            jc += nc;
        }
        });
    }
}
