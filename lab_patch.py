# measures only: the memory of the conversation kept in several precisions (KV=k,v,q), and which experts were used (ROUTES=file)
import sys
p='crates/core/src/big.rs'; s=open(p).read()
def R(a,b):
    global s
    assert a in s,a; s=s.replace(a,b,1)
R('pub struct Said { k: Vec<Vec<i8>>,','pub struct Said { kf: Vec<Vec<f32>>, vf: Vec<Vec<f32>>, k: Vec<Vec<i8>>,'); R('*said = Said { k: vec![vec![]; l],','*said = Said { kf: vec![vec![]; l], vf: vec![vec![]; l], k: vec![vec![]; l],')
R('/// A piece of work for one core','''pub static M: [std::sync::atomic::AtomicUsize; 3] = [const { std::sync::atomic::AtomicUsize::new(9) }; 3]; fn mode(i: usize) -> usize { M[i].load(std::sync::atomic::Ordering::Relaxed) }
pub static FEW: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
/// 0 as it is, 1 one scale, 2 a scale for 32, 3 sixteen bits, 4 a scale for 16
fn fake(x: &[f32], how: usize, o: &mut [f32]) { let by = match how { 1 => x.len(), 2 => 32, 4 => 16, _ => 1 }; if how == 3 { for (o, x) in o.iter_mut().zip(x) { *o = f16_to_f32(f32_to_f16(*x)) } return } if how == 0 { o.copy_from_slice(x); return } for (o, x) in o.chunks_mut(by).zip(x.chunks(by)) { let m = x.iter().fold(0f32, |a, b| a.max(b.abs())); if m == 0.0 { o.fill(0.0); continue } for (o, x) in o.iter_mut().zip(x) { *o = (x * 127.0 / m).round() * m / 127.0 } } }
/// A piece of work for one core''')
R('            // every head looks back:','''            if mode(0) != 9 { for g in 0..nkv { let l = li * nkv + g; for (all, y, how) in [(&mut said.kf[l], &k, mode(0)), (&mut said.vf[l], &v, mode(1))] { all.resize((p0 + n) * hd, 0.0); for i in 0..n { let at = p0 + i; fake(&y[i * kd + g * hd..i * kd + g * hd + hd], how, &mut all[at * hd..at * hd + hd]) } } }
                let po = SPtr(o.as_mut_ptr()); let said = &*said; let q = &q; pfor(n * cfg.heads, |t| { let (i, h) = (t / cfg.heads, t % cfg.heads); let l = li * nkv + h / rep; let mut qb = vec![0f32; hd]; fake(&q[i * qd + h * hd..i * qd + h * hd + hd], mode(2), &mut qb); let e = p0 + i + 1; let mut w = vec![0f32; e]; dots(&qb, &said.kf[l][..e * hd], hd, &mut w); for w in &mut w { *w *= cfg.attn_scale() } let m = vmax(&w); let z = 1.0 / exp_sub_sum(&mut w, m); let mut c = [0u64; 6]; for w in &w { let w = w * z; c[0] += 1; for (i, t) in [1e-7, 1e-6, 1e-5, 1e-4, 1e-3].into_iter().enumerate() { c[i + 1] += (w > t) as u64 } } for i in 0..6 { FEW[i].fetch_add(c[i], std::sync::atomic::Ordering::Relaxed); }
                    let o = unsafe { po.slice(i * qd + h * hd, hd) }; o.fill(0.0); for j in 0..e { more(o, &said.vf[l][j * hd..j * hd + hd], w[j] * z) } }); }
            // every head looks back:''')
R('            { let po = SPtr(o.as_mut_ptr()); let said','            if mode(0) == 9 { let po = SPtr(o.as_mut_ptr()); let said')
R('        let mut start = vec![0usize; e.experts + 1];','''        if let Ok(f) = std::env::var("ROUTES") { use std::io::Write; std::fs::OpenOptions::new().create(true).append(true).open(f).unwrap().write_all(&[&[li as u8, (n & 255) as u8, (n >> 8) as u8][..], &to.iter().map(|t| t.0 as u8).collect::<Vec<_>>()].concat()).unwrap() }
        let mut start = vec![0usize; e.experts + 1];''')
open(p,'w').write(s)
