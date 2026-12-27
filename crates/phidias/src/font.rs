//! Letters, read from a TrueType file.
use crate::{geom::P2, Res};

pub struct Font<'a> { d: &'a [u8], glyf: usize, loca: usize, long: bool, cmap: usize, hmtx: usize, nh: usize, kern: Option<usize>, pub em: f32, pub cap: f32 }
impl<'a> Font<'a> {
    pub fn new(d: &'a [u8]) -> Res<Font<'a>> {
        let u16 = |i: usize| d.get(i..i + 2).map_or(0, |b| (b[0] as usize) << 8 | b[1] as usize); let u32 = |i: usize| u16(i) << 16 | u16(i + 2); if !(d.starts_with(&[0, 1, 0, 0]) || d.starts_with(b"true")) { return Err("this font is not a TrueType file (.ttf)".into()) }
        let find = |t: &[u8; 4]| (0..u16(4)).map(|i| 12 + i * 16).find(|&i| d.get(i..i + 4) == Some(t)).map(|i| u32(i + 8)); let need = |t: &[u8; 4]| find(t).ok_or_else(|| format!("this font has no {} part", String::from_utf8_lossy(t))); let head = need(b"head")?; let cm = need(b"cmap")?;
        let mut cmap = 0; let mut best = 0; for i in 0..u16(cm + 2) { let r = cm + 4 + i * 8; let s = cm + u32(r + 4); let v = match u16(s) { 12 => 2, 4 => 1, _ => 0 }; if v > best { best = v; cmap = s } } if best == 0 { return Err("this font has no table of letters that I can read".into()) }
        let em = u16(head + 18) as f32; let cap = find(b"OS/2").filter(|&o| u16(o) >= 2).map_or(0.7, |o| u16(o + 88) as f32 / em); Ok(Font { d, glyf: need(b"glyf")?, loca: need(b"loca")?, long: u16(head + 50) == 1, cmap, hmtx: need(b"hmtx")?, nh: u16(need(b"hhea")? + 34), kern: find(b"kern"), em, cap: if cap > 0.2 { cap } else { 0.7 } })
    }
    fn u(&self, i: usize) -> usize { self.d.get(i..i + 2).map_or(0, |b| (b[0] as usize) << 8 | b[1] as usize) }
    fn l(&self, i: usize) -> usize { self.u(i) << 16 | self.u(i + 2) }
    fn i(&self, i: usize) -> f32 { self.u(i) as u16 as i16 as f32 }
    pub fn glyph(&self, c: char) -> usize {
        let (t, c) = (self.cmap, c as usize); if self.u(t) == 12 { let n = self.l(t + 12); for i in 0..n { let g = t + 16 + i * 12; if c >= self.l(g) && c <= self.l(g + 4) { return self.l(g + 8) + c - self.l(g) } } return 0 }
        let n = self.u(t + 6) / 2; for i in 0..n { let e = self.u(t + 14 + i * 2); if c <= e { let s = self.u(t + 16 + n * 2 + i * 2); if c < s { return 0 } let dl = self.u(t + 16 + n * 4 + i * 2); let ro = t + 16 + n * 6 + i * 2; let r = self.u(ro); return if r == 0 { (c + dl) & 0xffff } else { let g = self.u(ro + r + (c - s) * 2); if g == 0 { 0 } else { (g + dl) & 0xffff } } } } 0
    }
    pub fn advance(&self, g: usize) -> f32 { self.u(self.hmtx + g.min(self.nh - 1) * 4) as f32 / self.em }
    pub fn kern(&self, a: usize, b: usize) -> f32 { let Some(k) = self.kern else { return 0.0 }; let n = self.u(k + 2); let mut t = k + 4; for _ in 0..n { if self.u(t + 4) >> 8 == 0 { for i in 0..self.u(t + 6) { let p = t + 14 + i * 6; if self.u(p) == a && self.u(p + 2) == b { return self.i(p + 4) / self.em } } } t += self.u(t + 2) } 0.0 }
    /// The outlines of a letter, one em high, its curves cut into `n` pieces.
    pub fn outline(&self, g: usize, n: usize, deep: usize) -> Vec<Vec<P2>> {
        let at = |g: usize| if self.long { self.l(self.loca + g * 4) } else { self.u(self.loca + g * 2) * 2 }; let (a, b) = (at(g), at(g + 1)); if a >= b || deep > 5 { return vec![] } let p = self.glyf + a; let nc = self.i(p); let mut o = vec![];
        if nc < 0.0 { // made of other letters, like an accent on an e
            let mut q = p + 10; loop { let f = self.u(q); let g2 = self.u(q + 2); q += 4; let (dx, dy); if f & 1 != 0 { (dx, dy) = (self.i(q), self.i(q + 2)); q += 4 } else { let b = |i: usize| self.d.get(i).map_or(0.0, |x| *x as i8 as f32); (dx, dy) = (b(q), b(q + 1)); q += 2 } let f2 = |i: usize| self.i(i) / 16384.0; let mut m = [1.0, 0.0, 0.0, 1.0]; if f & 8 != 0 { m[0] = f2(q); m[3] = m[0]; q += 2 } else if f & 0x40 != 0 { m[0] = f2(q); m[3] = f2(q + 2); q += 4 } else if f & 0x80 != 0 { m = [f2(q), f2(q + 2), f2(q + 4), f2(q + 6)]; q += 8 }
                for r in self.outline(g2, n, deep + 1) { let mut r: Vec<P2> = r.iter().map(|v| [v[0] * m[0] + v[1] * m[2] + dx / self.em, v[0] * m[1] + v[1] * m[3] + dy / self.em]).collect(); if m[0] * m[3] - m[1] * m[2] < 0.0 { r.reverse() } o.push(r) } if f & 0x20 == 0 { return o } }
        }
        let nc = nc as usize; let ends: Vec<usize> = (0..nc).map(|i| self.u(p + 10 + i * 2)).collect(); let np = ends.last().map_or(0, |e| e + 1); let mut q = p + 10 + nc * 2; q += 2 + self.u(q); let byte = |i: usize| self.d.get(i).copied().unwrap_or(0); let mut fl = vec![]; while fl.len() < np { let f = byte(q); q += 1; fl.push(f); if f & 8 != 0 { for _ in 0..byte(q) { fl.push(f) } q += 1 } } let mut read = |s: u8, same: u8| -> Vec<f32> { let mut v = 0.0; (0..np).map(|i| { let f = fl[i]; if f & s != 0 { let d = byte(q) as f32; q += 1; v += if f & same != 0 { d } else { -d } } else if f & same == 0 { v += self.i(q); q += 2 } v }).collect() }; let xs = read(2, 16); let ys = read(4, 32);
        let mut s = 0; for e in ends { let k = e + 1 - s; if k < 2 { s = e + 1; continue } let pt = |i: usize| { let i = s + i % k; ([xs[i] / self.em, ys[i] / self.em], fl[i] & 1 != 0) }; let mid = |a: P2, b: P2| [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]; let first = (0..k).find(|&i| pt(i).1); let (st, from) = match first { Some(i) => (pt(i).0, i), None => (mid(pt(0).0, pt(1).0), 0) }; let mut r = vec![st]; let mut cur = st; let mut ctl: Option<P2> = None;
            let curve = |r: &mut Vec<P2>, a: P2, c: P2, b: P2| for j in 1..=n { let t = j as f32 / n as f32; let u = 1.0 - t; r.push([a[0] * u * u + 2.0 * c[0] * u * t + b[0] * t * t, a[1] * u * u + 2.0 * c[1] * u * t + b[1] * t * t]) };
            for i in 1..=k { let (v, on) = if i == k && first.is_some() { (st, true) } else { pt(from + i) }; match (ctl, on) { (None, true) => { r.push(v); cur = v } (None, false) => ctl = Some(v), (Some(c), true) => { curve(&mut r, cur, c, v); cur = v; ctl = None } (Some(c), false) => { let m = mid(c, v); curve(&mut r, cur, c, m); cur = m; ctl = Some(v) } } } if let Some(c) = ctl { curve(&mut r, cur, c, st) } r.pop(); o.push(r); s = e + 1 } o
    }
}
/// The outlines of a line of text, a capital being one high, and its width.
pub fn write(f: &Font, s: &str, spacing: f32, n: usize) -> (Vec<Vec<P2>>, f32) {
    let k = 1.0 / f.cap; let mut x = 0.0; let mut y = 0.0; let mut wide = 0.0f32; let mut last = None; let mut o = vec![];
    for c in s.chars() { if c == '|' { wide = wide.max(x); x = 0.0; y -= 1.45; last = None; continue } let g = f.glyph(c); if let Some(l) = last { x += f.kern(l, g) * k } for r in f.outline(g, n, 0) { o.push(r.iter().map(|p| [p[0] * k + x, p[1] * k + y]).collect()) } x += f.advance(g) * k + spacing; last = Some(g) } (o, wide.max(x - spacing))
}
