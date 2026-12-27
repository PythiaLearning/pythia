//! From light to a picture: clean the grain, let bright things shine, fit the light into what a screen can show.
use crate::{math::*, trace::Film};

#[cfg(feature = "parallel")] fn rows(n: usize, w: usize, f: impl Fn(usize, &mut [V3]) + Sync + Send) -> Vec<V3> { use rayon::prelude::*; let mut o = vec![ZERO; n * w]; o.par_chunks_mut(w).enumerate().for_each(|(y, r)| f(y, r)); o }
#[cfg(not(feature = "parallel"))] fn rows(n: usize, w: usize, f: impl Fn(usize, &mut [V3])) -> Vec<V3> { let mut o = vec![ZERO; n * w]; o.chunks_mut(w).enumerate().for_each(|(y, r)| f(y, r)); o }

/// Take the grain out. Pixels are averaged with others that look alike: alike around them in the light itself, and alike
/// in what they show (matter, direction, distance). Each half of the light is weighed by the other one, so that grain
/// cannot recognise itself.
pub fn clean(f: &Film, strength: f32) -> Vec<V3> {
    let (w, h) = (f.w, f.h); let n = w * h; if strength <= 0.0 || f.n < 2 { return f.color() }
    // light without the colour of the matter, so that patterns stay sharp
    let al: Vec<V3> = f.albedo.iter().map(|a| a.max(V3::all(0.03))).collect(); let squash = |c: V3| c.map(|x| (1.0 + x.max(0.0)).ln()); let open = |c: V3| c.map(|x| x.exp() - 1.0); let split = |b: &[V3]| -> Vec<V3> { b.iter().zip(&al).map(|(&c, &a)| squash(c / a)).collect() }; let (a, b) = (split(&f.a), split(&f.b));
    // how unsure each pixel is: half the difference, smoothed a little
    let raw: Vec<f32> = a.iter().zip(&b).map(|(&x, &y)| { let d = x - y; d.dot(d) / 6.0 }).collect(); let blur = |v: &[f32], r: i32| -> Vec<f32> { let pass = |v: &[f32], sx: i32, sy: i32| -> Vec<f32> { let mut o = vec![0.0; n]; let line = |y: usize, row: &mut [f32]| for x in 0..w { let (mut s, mut k) = (0.0, 0.0); for q in -r..=r { let (i, j) = (x as i32 + q * sx, y as i32 + q * sy); if i >= 0 && j >= 0 && (i as usize) < w && (j as usize) < h { s += v[j as usize * w + i as usize]; k += 1.0 } } row[x] = s / k };
        #[cfg(feature = "parallel")] { use rayon::prelude::*; o.par_chunks_mut(w).enumerate().for_each(|(y, r)| line(y, r)) } #[cfg(not(feature = "parallel"))] o.chunks_mut(w).enumerate().for_each(|(y, r)| line(y, r)); o }; pass(&pass(v, 1, 0), 0, 1) }; let var = blur(&raw, 2);
    let zs = f.far; let k2 = 0.45 * 0.45 / (strength * strength).max(1e-3); let depth = &f.depth;
    // one distance to a neighbour at a time, for all pixels of a band: what one pixel works out for it serves the ones beside it
    const R: i32 = 6; let offs: Vec<(i32, i32)> = (-R..=R).flat_map(|y| (-R..=R).map(move |x| (x, y))).filter(|(x, y)| x * x + y * y <= 9 || (x + y) & 1 == 0).collect(); // further out one in two is enough
    let near = |c: f32| (-c).exp(); let band = |y0: usize, out: &mut [V3]| { let y1 = (y0 + out.len() / w).min(h); let rows = y1 - y0; let (lo, hi) = (y0.saturating_sub(1), (y1 + 1).min(h)); let hh = hi - lo; let m = rows * w; let mut sum = vec![[0f32; 8]; m]; let (mut da, mut db, mut ta, mut tb) = (vec![0f32; hh * w], vec![0f32; hh * w], vec![0f32; hh * w], vec![0f32; hh * w]);
        for &(dx, dy) in &offs { let (xa, xb) = (((-dx).max(0)) as usize, (w as i32 - dx.max(0)).max(0) as usize); if xa >= xb { continue } da.fill(-1.0); db.fill(-1.0);
            for y in lo..hi { let v = y as i32 + dy; if v < 0 || v as usize >= h { continue } let (r, q) = (y * w, v as usize * w); let o = (y - lo) * w; for x in xa..xb { let (p, n) = (r + x, q + (x as i32 + dx) as usize); let (vp, vn) = (var[p], var[n]); let (ea, eb) = (a[p] - a[n], b[p] - b[n]); let (base, k) = ((vp + vn.min(vp)) * 2.0, 1.0 / (1e-5 + (vp + vn) * 2.0)); da[o + x] = (ea.dot(ea) * (1.0 / 3.0) - base) * k; db[o + x] = (eb.dot(eb) * (1.0 / 3.0) - base) * k } }
            // the mean over three by three pixels, across then down
            for (d, t) in [(&mut da, &mut ta), (&mut db, &mut tb)] { for y in 0..hh { let r = &d[y * w..y * w + w]; let o = &mut t[y * w..y * w + w]; for x in xa..xb { let (l, g) = (x.max(xa + 1) - 1, (x + 1).min(xb - 1)); o[x] = r[l] + r[x] + r[g] } } }
            for y in y0..y1 { let v = y as i32 + dy; if v < 0 || v as usize >= h { continue } let (r, q) = (y * w, v as usize * w); let c = y - lo; let ok = |k: usize| { let v = (k + lo) as i32 + dy; v >= 0 && (v as usize) < h }; let up = if c > 0 && ok(c - 1) { c - 1 } else { c }; let dn = if c + 1 < hh && ok(c + 1) { c + 1 } else { c };
                for x in xa..xb { let (i, j) = (r + x, q + (x as i32 + dx) as usize); let dn3 = f.normal[i] - f.normal[j]; let (aa, ab) = (f.albedo[i], f.albedo[j]); let rel = (aa - ab) / (aa + ab + V3::all(0.03)); let (za, zb) = (depth[i], depth[j]); let zz = (za - zb) / (0.02 * zs + 0.04 * za); let al = f.alpha[i] - f.alpha[j]; let ft = dn3.dot(dn3) * 6.0 + rel.dot(rel) * 26.0 + zz * zz * 0.6 + al * al * 40.0; if ft > 7.0 { continue }
                    let (ga, gb) = ((ta[up * w + x] + ta[c * w + x] + ta[dn * w + x]) * (k2 / 9.0), (tb[up * w + x] + tb[c * w + x] + tb[dn * w + x]) * (k2 / 9.0)); let s = &mut sum[(y - y0) * w + x]; let (la, lb) = (ga.max(0.0) + ft, gb.max(0.0) + ft);
                    if lb < 9.0 { let k = near(lb); let c = a[j]; s[0] += c.x * k; s[1] += c.y * k; s[2] += c.z * k; s[3] += k } if la < 9.0 { let k = near(la); let c = b[j]; s[4] += c.x * k; s[5] += c.y * k; s[6] += c.z * k; s[7] += k } } } }
        for (o, s) in out.iter_mut().zip(&sum) { let (p, q) = (0.5 / s[3].max(1e-9), 0.5 / s[7].max(1e-9)); *o = v3(s[0] * p + s[4] * q, s[1] * p + s[5] * q, s[2] * p + s[6] * q) } };
    let mut mid = vec![ZERO; n]; #[cfg(feature = "parallel")] { use rayon::prelude::*; mid.par_chunks_mut(w * 16).enumerate().for_each(|(k, r)| band(k * 16, r)) } #[cfg(not(feature = "parallel"))] mid.chunks_mut(w * 16).enumerate().for_each(|(k, r)| band(k * 16, r));
    mid.iter().zip(&al).map(|(&c, &a)| open(c) * a).collect()
}

/// Bright things spill a little light around them.
pub fn bloom(c: &mut [V3], w: usize, h: usize, k: f32) {
    if k <= 0.0 { return } let mut lv: Vec<(Vec<V3>, usize, usize)> = vec![(c.iter().map(|x| { let t = x.top(); if t > 1.0 { *x * ((t - 1.0) / t).min(1.0) * (40.0 / t.max(40.0)) } else { ZERO } }).collect(), w, h)];
    while lv.len() < 7 && lv.last().unwrap().1 > 8 && lv.last().unwrap().2 > 8 { let (s, w, h) = lv.last().unwrap(); let (nw, nh) = (w.div_ceil(2), h.div_ceil(2)); let g = [1.0f32, 3.0, 3.0, 1.0]; let o = rows(nh, nw, |y, r| for x in 0..nw { let mut a = ZERO; for (j, gy) in g.iter().enumerate() { for (i, gx) in g.iter().enumerate() { let (u, v) = ((2 * x + i).saturating_sub(1).min(w - 1), (2 * y + j).saturating_sub(1).min(h - 1)); a += s[v * w + u] * (gx * gy / 64.0) } } r[x] = a }); lv.push((o, nw, nh)) }
    while lv.len() > 1 { let (s, sw, sh) = lv.pop().unwrap(); let (d, dw, dh) = lv.last_mut().unwrap(); let (dw, dh) = (*dw, *dh); let o = rows(dh, dw, |y, r| for x in 0..dw { let (fx, fy) = ((x as f32 - 0.5) * 0.5, (y as f32 - 0.5) * 0.5); let (i, j) = (fx.floor(), fy.floor()); let (a, b) = (fx - i, fy - j); let p = |i: f32, j: f32| s[(j.max(0.0) as usize).min(sh - 1) * sw + (i.max(0.0) as usize).min(sw - 1)]; r[x] = p(i, j).mix(p(i + 1.0, j), a).mix(p(i, j + 1.0).mix(p(i + 1.0, j + 1.0), a), b) }); for (x, y) in d.iter_mut().zip(o) { *x = *x * 0.55 + y } }
    for (x, y) in c.iter_mut().zip(&lv[0].0) { *x += *y * k }
}

/// Khronos PBR Neutral: colours stay what they are, and only the brightest are folded back into range.
pub fn tone(c: V3) -> V3 {
    let s = 0.8 - 0.04; let x = c.x.min(c.y).min(c.z); let off = if x < 0.08 { x - 6.25 * x * x } else { 0.04 }; let c = c - V3::all(off); let p = c.top(); if p < s { return c } let d = 1.0 - s; let np = 1.0 - d * d / (p + d - s); let c = c * (np / p); let g = 1.0 - 1.0 / (0.15 * (p - np) + 1.0); c.mix(V3::all(np), g)
}
fn srgb(x: f32) -> f32 { let x = x.clamp(0.0, 1.0); if x <= 0.0031308 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 } }
/// Eight bits a colour, with a grain finer than a step so that soft gradients show no bands. `back`: see-through where nothing is.
pub fn bytes(c: &[V3], w: usize, exposure: f32, flat: Option<&[f32]>, clear: bool) -> Vec<u8> {
    let k = 2f32.powf(exposure); let mut o = Vec::with_capacity(c.len() * if clear { 4 } else { 3 });
    for (i, &x) in c.iter().enumerate() { let a = flat.map_or(1.0, |f| f[i]); let q = tone(x * k); let g = hash2(i as u32 % w as u32, i as u32 / w as u32); let n = ((g & 0xffff) as f32 + (g >> 16) as f32) / 65536.0 - 1.0; for j in 0..3 { let v = if clear && a > 0.0 { q[j] / a } else { q[j] }; o.push((srgb(v) * 255.0 + 0.5 + n * 0.5).clamp(0.0, 255.0) as u8) } if clear { o.push((a * 255.0 + 0.5) as u8) } } o
}
/// A PNG file.
pub fn png(px: &[u8], w: usize, h: usize) -> Vec<u8> {
    let ch = px.len() / (w * h); let row = w * ch; let mut raw = Vec::with_capacity((row + 1) * h);
    for y in 0..h { let r = &px[y * row..(y + 1) * row]; raw.push(4); for x in 0..row { let a = if x >= ch { r[x - ch] } else { 0 } as i32; let b = if y > 0 { px[(y - 1) * row + x] } else { 0 } as i32; let c = if x >= ch && y > 0 { px[(y - 1) * row + x - ch] } else { 0 } as i32; let p = a + b - c; let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs()); let q = if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }; raw.push(r[x].wrapping_sub(q as u8)) } }
    let crc = |t: &[u8], d: &[u8]| { let mut c = !0u32; for &b in t.iter().chain(d) { c ^= b as u32; for _ in 0..8 { c = if c & 1 != 0 { c >> 1 ^ 0xedb88320 } else { c >> 1 } } } !c }; let mut o = b"\x89PNG\r\n\x1a\n".to_vec(); let mut part = |t: &[u8], d: &[u8]| { o.extend((d.len() as u32).to_be_bytes()); o.extend(t); o.extend(d); o.extend(crc(t, d).to_be_bytes()) };
    let mut hd = vec![]; hd.extend((w as u32).to_be_bytes()); hd.extend((h as u32).to_be_bytes()); hd.extend([8, if ch == 4 { 6 } else { 2 }, 0, 0, 0]); part(b"IHDR", &hd); part(b"sRGB", &[0]); part(b"IDAT", &miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6)); part(b"IEND", &[]); o
}
