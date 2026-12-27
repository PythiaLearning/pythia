//! Things made of flat boards. Boards are put in place in 3D; where two of them meet, this file works out the tabs and
//! the slots that hold them together, then lays every board on a sheet and writes the drawing that a laser follows.
use crate::{math::*, Res};
use i_overlay::{core::{fill_rule::FillRule, overlay_rule::OverlayRule}, float::single::SingleFloatOverlay, mesh::float::{outline::offset::OutlineOffset, style::{LineJoin, OutlineStyle}}};

/// A point of a board, in millimetres, from its middle.
pub type P = [f64; 2];
/// An outline and its holes: the outline turns left, the holes turn right.
pub type Part = Vec<Vec<P>>;

/// What the boards are cut from, and how. A width of 0 stands for the smallest usual sheet that holds everything.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sheet { /** how thick */ pub t: f64, pub w: f64, pub h: f64, /** the width of the line that the laser burns */ pub kerf: f64, /** how long a tab is, or 0 to choose */ pub tabs: f64, /** between two parts on the sheet */ pub margin: f64, /** room left around a tab */ pub play: f64, /** how far the boards are pulled away from each other */ pub apart: f64, /** 0 put together, 1 flat on the sheet */ pub laid: f64 }
impl Default for Sheet { fn default() -> Sheet { Sheet { t: 3.0, w: 0.0, h: 0.0, kerf: 0.15, tabs: 0.0, margin: 4.0, play: 0.0, apart: 0.0, laid: 0.0 } } }

#[derive(Clone, Debug, Default)]
pub struct Board { /** the outline as it was asked for, then as it is cut */ pub parts: Vec<Part>, /** what is only engraved */ pub marks: Vec<Part>, /** its middle, with its face towards z */ pub m: M34, /** holds to nothing */ pub loose: bool, pub hidden: bool, pub line: u32, pub key: u64, pub mat: Option<crate::scene::Mat> }

// ---- flat shapes

/// Everything stays on a grid of a ten-thousandth of a millimetre, so that edges that touch are the same edge.
pub fn snap(v: f64) -> f64 { (v * 1e4).round() / 1e4 }
fn grid(v: Vec<Part>) -> Vec<Part> { v.into_iter().map(|p| p.into_iter().map(|r| { let mut r: Vec<P> = r.into_iter().map(|q| [snap(q[0]), snap(q[1])]).collect(); r.dedup(); while r.len() > 1 && r[0] == r[r.len() - 1] { r.pop(); } r }).filter(|r| r.len() > 2).collect::<Part>()).filter(|p| !p.is_empty()).collect() }
fn both(a: &[Part], b: &[Part], rule: OverlayRule) -> Vec<Part> { grid(grid(a.to_vec()).overlay(&grid(b.to_vec()), rule, FillRule::NonZero)) }
pub fn less(a: &[Part], b: &[Part]) -> Vec<Part> { if a.is_empty() || b.is_empty() { a.to_vec() } else { both(a, b, OverlayRule::Difference) } }
pub fn plus(a: &[Part], b: &[Part]) -> Vec<Part> { both(a, b, OverlayRule::Union) }
pub fn common(a: &[Part], b: &[Part]) -> Vec<Part> { if a.is_empty() || b.is_empty() { vec![] } else { both(a, b, OverlayRule::Intersect) } }
/// Outlines in any order and any direction, sorted into shapes with their holes.
pub fn tidy(rings: Vec<Vec<P>>) -> Vec<Part> { let none: Vec<Vec<P>> = vec![]; grid(grid(vec![rings]).concat().overlay(&none, OverlayRule::Subject, FillRule::EvenOdd)) }
pub fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Part { vec![vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]] }
/// A rectangle around the middle, its corners rounded by `r`.
pub fn slab(w: f64, h: f64, r: f64) -> Part {
    let r = r.min(w * 0.5).min(h * 0.5); let (x, y) = (w * 0.5, h * 0.5); if r <= 1e-6 { return rect(-x, -y, x, y) } let n = steps(r) / 4; let mut o = vec![];
    for (cx, cy, a) in [(x - r, y - r, 0.0f64), (r - x, y - r, 90.0), (r - x, r - y, 180.0), (x - r, r - y, 270.0)] { for i in 0..=n { let q = (a + 90.0 * i as f64 / n as f64).to_radians(); o.push([cx + r * q.cos(), cy + r * q.sin()]) } }
    o.dedup_by(|a, b| (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-9); vec![o]
}
pub fn disc(r: f64) -> Part { let n = steps(r); vec![(0..n).map(|i| { let q = i as f64 / n as f64 * std::f64::consts::TAU; [r * q.cos(), r * q.sin()] }).collect()] }
/// Enough sides to stay within a hundredth of a millimetre of the circle.
fn steps(r: f64) -> usize { ((std::f64::consts::PI / (1.0 - 0.01 / r.max(0.02)).acos()).ceil() as usize).clamp(24, 720).next_multiple_of(4) }
pub fn area(p: &Part) -> f64 { p.iter().map(|r| turn(r)).sum() }
fn turn(r: &[P]) -> f64 { let n = r.len(); (0..n).map(|i| { let (a, b) = (r[i], r[(i + 1) % n]); a[0] * b[1] - b[0] * a[1] }).sum::<f64>() * 0.5 }
pub fn bounds(p: &[Part]) -> (P, P) { let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]); for q in p.iter().flatten().flatten() { for i in 0..2 { lo[i] = lo[i].min(q[i]); hi[i] = hi[i].max(q[i]) } } (lo, hi) }
pub fn has(p: &[Part], q: P) -> bool { let mut c = false; for r in p.iter().flatten() { let n = r.len(); for i in 0..n { let (a, b) = (r[i], r[(i + 1) % n]); if (a[1] > q[1]) != (b[1] > q[1]) && q[0] < (b[0] - a[0]) * (q[1] - a[1]) / (b[1] - a[1]) + a[0] { c = !c } } } c }

// ---- where two boards meet

type D3 = [f64; 3];
fn dot(a: D3, b: D3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: D3, b: D3) -> D3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn sub(a: D3, b: D3) -> D3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn along(a: D3, d: D3, k: f64) -> D3 { [a[0] + d[0] * k, a[1] + d[1] * k, a[2] + d[2] * k] }
fn unit(a: D3) -> D3 { let l = dot(a, a).sqrt().max(1e-12); [a[0] / l, a[1] / l, a[2] / l] }
#[derive(Clone, Copy)]
struct Frame { o: D3, x: D3, y: D3, z: D3 }
impl Frame {
    fn of(m: &M34) -> Frame { let c = |j: usize| [m.0[0][j] as f64, m.0[1][j] as f64, m.0[2][j] as f64]; let x = unit(c(0)); let z = unit(cross(x, c(1))); Frame { o: c(3), x, y: cross(z, x), z } }
    fn flat(&self, p: D3) -> P { let q = sub(p, self.o); [dot(q, self.x), dot(q, self.y)] }
    fn dir(&self, d: D3) -> P { [dot(d, self.x), dot(d, self.y)] }
}
/// The stretches of a line `p + s d` that are inside a shape.
fn cuts(parts: &[Part], p: P, d: P) -> Vec<(f64, f64)> {
    let mut v = vec![]; for r in parts.iter().flatten() { let n = r.len(); for i in 0..n { let (a, b) = (r[i], r[(i + 1) % n]); let side = |q: P| (q[0] - p[0]) * -d[1] + (q[1] - p[1]) * d[0]; let (u, w) = (side(a), side(b)); if (u > 0.0) != (w > 0.0) { let k = u / (u - w); let q = [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]; v.push((q[0] - p[0]) * d[0] + (q[1] - p[1]) * d[1]) } } }
    v.sort_by(f64::total_cmp); v.chunks_exact(2).map(|c| (c[0], c[1])).collect()
}
fn within(v: &[(f64, f64)], s: f64) -> bool { v.iter().any(|x| s > x.0 && s < x.1) }

/// How one board stands in the joint: the frame of the joint seen in its plane, and what it has on each side of the other.
struct Side { /** the start of the joint, its direction, and the way through the other board */ p: P, d: P, n: P, below: Vec<(f64, f64)>, above: Vec<(f64, f64)>, inside: Vec<(f64, f64)>, /** thickness of the other board */ t: f64 }
impl Side {
    fn new(b: &[Part], f: &Frame, p0: D3, d: D3, other: D3, t: f64) -> Side { let (p, d, n) = (f.flat(p0), f.dir(d), f.dir(other)); let e = t * 0.5 + (t * 0.2).min(0.437); let at = |k: f64| cuts(b, [p[0] + n[0] * k, p[1] + n[1] * k], d); Side { p, d, n, below: at(-e), above: at(e), inside: at(0.0), t } }
    /// A rectangle of the joint: from `a` to `b` along it, and from `lo` to `hi` through the other board.
    fn rect(&self, a: f64, b: f64, lo: f64, hi: f64) -> Part { let q = |s: f64, k: f64| [snap(self.p[0] + self.d[0] * s + self.n[0] * k), snap(self.p[1] + self.d[1] * s + self.n[1] * k)]; let mut r = vec![q(a, lo), q(b, lo), q(b, hi), q(a, hi)]; if turn(&r) < 0.0 { r.reverse() } vec![r] }
    /// Where the other board goes through, with some room.
    fn slot(&self, a: f64, b: f64, room: f64) -> Part { self.rect(a, b, -self.t * 0.5 - room, self.t * 0.5 + room) }
    /// What the board gives up at its end, and a tab, which holds on to the board on the side where there is some.
    fn end(&self, a: f64, b: f64) -> Part { let (lo, hi) = self.reach(a, b, 0.0, 0.4); self.rect(a, b, lo, hi) }
    fn tab(&self, a: f64, b: f64) -> Part { let (lo, hi) = self.reach(a, b, 0.5, 0.0); self.rect(a, b, lo, hi) }
    fn reach(&self, a: f64, b: f64, mine: f64, out: f64) -> (f64, f64) { let h = self.t * 0.5; if within(&self.below, (a + b) * 0.5) { (-h - mine, h + out) } else { (-h - out, h + mine) } }
    fn way(&self, s: f64) -> u8 { within(&self.below, s) as u8 + within(&self.above, s) as u8 }
    /// Whether the board stops at `s`, so that another one can slide in from there.
    fn open(&self, s: f64) -> bool { self.inside.iter().any(|x| (x.0 - s).abs() < 0.05 || (x.1 - s).abs() < 0.05) }
}

/// Cut the tabs and the slots of all the boards. What comes back is ready to be cut and put together.
pub fn join(boards: &mut [Board], sh: &Sheet) -> Res<()> {
    let n = boards.len(); let f: Vec<Frame> = boards.iter().map(|b| Frame::of(&b.m)).collect(); for b in boards.iter_mut() { b.parts = grid(std::mem::take(&mut b.parts)) } let raw: Vec<Vec<Part>> = boards.iter().map(|b| b.parts.clone()).collect(); let t = sh.t; let half = sh.play * 0.5;
    let (mut off, mut on, mut hole): (Vec<Vec<Part>>, Vec<Vec<Part>>, Vec<Vec<Part>>) = (vec![vec![]; n], vec![vec![]; n], vec![vec![]; n]); let far: Vec<f64> = raw.iter().map(|p| { let (lo, hi) = bounds(p); lo[0].hypot(lo[1]).max(hi[0].hypot(hi[1])).max(lo[0].hypot(hi[1])).max(hi[0].hypot(lo[1])) + t }).collect();
    for i in 0..n { for j in i + 1..n {
        if boards[i].loose || boards[j].loose { continue } let gap = sub(f[j].o, f[i].o); if dot(gap, gap).sqrt() > far[i] + far[j] { continue } let c = dot(f[i].z, f[j].z).abs();
        if c > 0.999 { if dot(gap, f[i].z).abs() < t - 0.05 { let there: Vec<Part> = raw[j].iter().map(|p| p.iter().map(|r| { let mut r: Vec<P> = r.iter().map(|q| f[i].flat(along(along(f[j].o, f[j].x, q[0]), f[j].y, q[1]))).collect(); if dot(f[i].z, f[j].z) < 0.0 { r.reverse() } r }).collect()).collect(); if common(&raw[i], &there).iter().map(area).sum::<f64>() > 1.0 { return Err(format!("line {}: this board is in the same place as the one of line {}", boards[j].line, boards[i].line)) } } continue }
        if c > 1e-3 { continue }
        // the line where the middles of the two boards cross
        let d = unit(cross(f[i].z, f[j].z)); let p0 = along(f[i].o, f[j].z, dot(gap, f[j].z)); let a = Side::new(&raw[i], &f[i], p0, d, f[j].z, t); let b = Side::new(&raw[j], &f[j], p0, d, f[i].z, t);
        let mut at: Vec<f64> = [&a.below, &a.above, &b.below, &b.above].iter().flat_map(|v| v.iter().flat_map(|x| [x.0, x.1])).collect(); at.sort_by(f64::total_cmp); at.dedup_by(|x, y| (*x - *y).abs() < 1e-3);
        let mut runs: Vec<(f64, f64, u8, u8)> = vec![]; for w in at.windows(2) { let m = (w[0] + w[1]) * 0.5; let (x, y) = (a.way(m), b.way(m)); if x == 0 || y == 0 { /* a crumb of one inside the other */ if y > 0 { off[i].push(a.slot(w[0], w[1], 0.0)) } else if x > 0 { off[j].push(b.slot(w[0], w[1], 0.0)) } continue } match runs.last_mut() { Some(r) if (r.1 - w[0]).abs() < 1e-3 && r.2 == x && r.3 == y => r.1 = w[1], _ => runs.push((w[0], w[1], x, y)) } } if runs.is_empty() { continue }
        // where a third board stands across this joint
        let walls: Vec<(usize, f64, f64)> = (0..n).filter(|&k| k != i && k != j && !boards[k].loose && dot(f[k].z, d).abs() > 0.999).filter_map(|k| { let c = dot(sub(f[k].o, p0), d); let q = f[k].flat(along(p0, d, c)); let (ex, ey) = (f[k].dir(f[i].z), f[k].dir(f[j].z)); let e = t * 0.6; [(0.0, 0.0), (1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)].iter().any(|(g, h)| has(&raw[k], [q[0] + ex[0] * e * g + ey[0] * e * h, q[1] + ex[1] * e * g + ey[1] * e * h])).then_some((k, c - t * 0.5, c + t * 0.5)) }).collect();
        for (s0, s1, x, y) in runs {
            if s1 - s0 < 0.5 { continue } let odd = |l: f64| { let want = if sh.tabs > 0.0 { sh.tabs } else { (l / 7.0).min(40.0).max(4.0 * t) }; let most = (l / (1.2 * t)).floor().max(1.0); let k = (l / want).round().clamp(1.0, most).min(301.0) as usize; if k % 2 == 1 { k } else if (k + 1) as f64 <= most { k + 1 } else { k - 1 } };
            if x == 1 && y == 1 { // a corner: fingers, each board in turn, and the ends to the one that was written first
                off[i].push(a.end(s0, s1)); off[j].push(b.end(s0, s1)); let (mut u, mut v) = (s0, s1); for &(k, c0, c1) in &walls { if k > i { continue } if c0 <= u + 0.05 && c1 > u { u = c1 } if c1 >= v - 0.05 && c0 < v { v = c0 } } if v - u < 0.2 { continue }
                let k = odd(v - u); let l = (v - u) / k as f64; for q in 0..k { let (lo, hi) = (if q > 0 { u + l * q as f64 + half } else { u }, if q + 1 < k { u + l * (q + 1) as f64 - half } else { v }); if q % 2 == 0 { on[i].push(a.tab(lo, hi)) } else { on[j].push(b.tab(lo, hi)) } }
            } else if x != y { // one ends on the other: its tabs go through, between the boards that stand across
                let ((e, es), (g, gs)) = if x == 1 { ((i, &a), (j, &b)) } else { ((j, &b), (i, &a)) }; off[e].push(es.end(s0, s1)); let mut free = vec![(s0, s1)]; for &(_, c0, c1) in &walls { free = free.iter().flat_map(|&(u, v)| if c1 <= u || c0 >= v { vec![(u, v)] } else { vec![(u, c0), (c1, v)] }).collect() }
                for (u, v) in free { let w = v - u; if w < 1.5 * t { continue } let k = odd(w).max(3); let l = w / k as f64; for q in (1..k).step_by(2) { let (lo, hi) = if k == 3 { (u + w * 0.25, v - w * 0.25) } else { (u + l * q as f64, u + l * (q + 1) as f64) }; on[e].push(es.tab(lo, hi)); hole[g].push(gs.slot(lo - half, hi + half, half)) } }
            } else { // they cross: each gives half of the way, or one lets the other through
                let m = (s0 + s1) * 0.5; let (ea, eb) = ((a.open(s0), a.open(s1)), (b.open(s0), b.open(s1)));
                if ea.0 && eb.1 { hole[i].push(a.slot(s0 - 0.5, m + half, half)); hole[j].push(b.slot(m - half, s1 + 0.5, half)) } else if ea.1 && eb.0 { hole[i].push(a.slot(m - half, s1 + 0.5, half)); hole[j].push(b.slot(s0 - 0.5, m + half, half)) }
                else if eb.0 && eb.1 { hole[i].push(a.slot(s0 - half, s1 + half, half)) } else if ea.0 && ea.1 { hole[j].push(b.slot(s0 - half, s1 + half, half)) }
                else { return Err(format!("line {}: this board crosses the one of line {} and neither can slide into the other. Let one of them stop at the edge of the other", boards[j].line, boards[i].line)) }
            }
        }
    } }
    for i in 0..n { let mut p = less(&raw[i], &off[i]); if !on[i].is_empty() { p = plus(&p, &on[i]) } let p: Vec<Part> = less(&p, &hole[i]).into_iter().filter(|q| area(q) > 0.5).collect(); if p.is_empty() { return Err(format!("line {}: nothing is left of this board once its slots are cut", boards[i].line)) } boards[i].marks = common(&boards[i].marks, &p); boards[i].parts = p }
    Ok(())
}
/// How much matter two boards both claim, in cubic millimetres, and how much of their joint is empty: both should be nothing.
pub fn clash(a: &Board, b: &Board, t: f64) -> f64 {
    let (f, g) = (Frame::of(&a.m), Frame::of(&b.m)); if dot(f.z, g.z).abs() > 1e-3 { return 0.0 } let wide = |b: &Board| { let (lo, hi) = bounds(&b.parts); lo[0].abs().max(hi[0].abs()) + lo[1].abs().max(hi[1].abs()) + t }; let gap = sub(g.o, f.o); if dot(gap, gap).sqrt() > wide(a) + wide(b) { return 0.0 } let d = unit(cross(f.z, g.z)); let p0 = along(f.o, g.z, dot(sub(g.o, f.o), g.z)); let (lo, hi) = bounds(&a.parts); let r = (hi[0] - lo[0]).hypot(hi[1] - lo[1]) + (sub(p0, f.o).iter().map(|x| x * x).sum::<f64>()).sqrt(); let (step, k) = (0.5, 4); let mut c = 0usize;
    let mut s = -r; while s < r { for u in 0..k { for v in 0..k { let q = |i: usize| ((i as f64 + 0.5) / k as f64 - 0.5) * t; let p = along(along(along(p0, d, s + 0.01), g.z, q(u)), f.z, q(v)); if has(&a.parts, f.flat(p)) && has(&b.parts, g.flat(p)) { c += 1 } } } s += step } c as f64 * step * (t / k as f64).powi(2)
}

// ---- on the sheet

#[derive(Clone, Copy, Debug)]
pub struct Spot { pub sheet: usize, /** where the middle of the board goes */ pub x: f64, pub y: f64, /** a quarter turn */ pub turned: bool }
/// The sheets that laser cutters and shops usually take, then a whole panel of plywood.
const USUAL: [(f64, f64); 7] = [(300.0, 200.0), (400.0, 300.0), (600.0, 400.0), (900.0, 600.0), (1300.0, 900.0), (1600.0, 1000.0), (2440.0, 1220.0)];
/// Choose the sheet when the text does not: the smallest that holds everything, or the one that takes the fewest.
pub fn choose(boards: &[Board], sh: &Sheet) -> Sheet { if sh.w > 0.0 { return *sh } let mut best: Option<(usize, Sheet)> = None; for (w, h) in USUAL { let s = Sheet { w, h, ..*sh }; if let Ok(p) = pack(boards, &s) { let n = p.iter().map(|x| x.sheet + 1).max().unwrap_or(1); if best.is_none_or(|b| n < b.0) { best = Some((n, s)) } if n == 1 { break } } } best.map_or(Sheet { w: 2440.0, h: 1220.0, ..*sh }, |b| b.1) }
/// A place for each board, the largest first, as low and as far left as it fits.
pub fn pack(boards: &[Board], sh: &Sheet) -> Res<Vec<Spot>> {
    let size: Vec<(P, P)> = boards.iter().map(|b| bounds(&b.parts)).collect(); let g = sh.margin.max(sh.kerf); let (sw, shh) = (sh.w - g, sh.h - g); let mut o = vec![Spot { sheet: 0, x: 0.0, y: 0.0, turned: false }; boards.len()]; let mut order: Vec<usize> = (0..boards.len()).collect(); let wh = |i: usize| (size[i].1[0] - size[i].0[0] + g, size[i].1[1] - size[i].0[1] + g); order.sort_by(|&a, &b| { let (p, q) = (wh(a), wh(b)); (q.0.max(q.1)).total_cmp(&p.0.max(p.1)).then(a.cmp(&b)) });
    // the skyline of each sheet: from where, how high
    let mut sky: Vec<Vec<(f64, f64)>> = vec![];
    for i in order {
        let (w, h) = wh(i); if !((w <= sw + 1e-6 && h <= shh + 1e-6) || (h <= sw + 1e-6 && w <= shh + 1e-6)) { return Err(format!("line {}: this board is {:.0} by {:.0} mm and does not fit on a sheet of {:.0} by {:.0}. Write a larger one, like sheet {} size 1000 600", boards[i].line, w - g, h - g, sh.w, sh.h, sh.t)) }
        let mut best: Option<(usize, f64, f64, bool)> = None; let mut s = 0;
        loop {
            if s == sky.len() { sky.push(vec![(0.0, 0.0)]) }
            for turned in [false, true] { let (w, h) = if turned { (h, w) } else { (w, h) }; for &(x, _) in &sky[s] { if x + w > sw + 1e-6 { continue } let y = (0..sky[s].len()).filter(|&k| sky[s][k].0 < x + w - 1e-9 && sky[s].get(k + 1).map_or(sw, |n| n.0) > x + 1e-9).map(|k| sky[s][k].1).fold(0.0, f64::max); if y + h > shh + 1e-6 { continue } if best.map_or(true, |b| (y + h, x) < (b.2 + if b.3 { wh(i).0 } else { wh(i).1 }, b.1)) { best = Some((s, x, y, turned)) } } }
            if best.is_some() { break } s += 1
        }
        let (s, x, y, turned) = best.unwrap(); let (w, h) = if turned { (h, w) } else { (w, h) }; let line = &mut sky[s]; let at = |l: &Vec<(f64, f64)>, x: f64| l.iter().rev().find(|p| p.0 <= x + 1e-9).map_or(0.0, |p| p.1); let after = at(line, x + w); line.retain(|p| p.0 < x - 1e-9 || p.0 > x + w - 1e-9); if x + w < sw - 1e-6 && !line.iter().any(|p| (p.0 - x - w).abs() < 1e-9) { line.push((x + w, after)) } line.push((x, y + h)); line.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (lo, hi) = size[i]; let m = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5]; let m = if turned { [-m[1], m[0]] } else { m }; o[i] = Spot { sheet: s, x: g + x + (w - g) * 0.5 - m[0], y: g + y + (h - g) * 0.5 - m[1], turned };
    } Ok(o)
}
/// Where each board is shown: put together, pulled apart, or on its way to the sheet.
pub fn places(boards: &[Board], sh: &Sheet, spots: Option<&[Spot]>) -> Vec<M34> {
    let n = boards.len().max(1) as f64; let last = spots.map_or(0, |s| s.iter().map(|s| s.sheet).max().unwrap_or(0)) as f64; let mut mid = [0.0; 3]; for b in boards { for (i, m) in mid.iter_mut().enumerate() { *m += b.m.0[i][3] as f64 / n } }
    // the highest leaves first
    let mut order: Vec<usize> = (0..boards.len()).collect(); order.sort_by(|&a, &b| boards[b].m.0[1][3].total_cmp(&boards[a].m.0[1][3])); let tall = boards.iter().map(|b| b.m.0[1][3].abs() as f64).fold(0.0, f64::max).max(sh.h * 0.15) * 1.2;
    // pulled apart, what was the lowest stays where it was and the rest goes up
    let away = |b: &Board| { let f = Frame::of(&b.m); let k = dot(sub(f.o, mid), f.z); let dir = if k.abs() > sh.t { if k > 0.0 { f.z } else { [-f.z[0], -f.z[1], -f.z[2]] } } else { [0.0, 1.0, 0.0] }; along(f.o, dir, sh.apart) }; let foot = |b: &Board, y: f64| { let f = Frame::of(&b.m); let (lo, hi) = bounds(&b.parts); y + (lo[0] * f.x[1]).min(hi[0] * f.x[1]) + (lo[1] * f.y[1]).min(hi[1] * f.y[1]) - f.z[1].abs() * sh.t * 0.5 }; let low = |g: &dyn Fn(&Board) -> f64| boards.iter().map(|b| foot(b, g(b))).fold(f64::MAX, f64::min); let up = (low(&|b| b.m.0[1][3] as f64) - low(&|b| away(b)[1])).max(0.0);
    boards.iter().enumerate().map(|(i, b)| {
        let f = Frame::of(&b.m); let o = along(away(b), [0.0, 1.0, 0.0], up); let v = |a: D3| v3(a[0] as f32, a[1] as f32, a[2] as f32); let frame = |x: D3, y: D3, z: D3, o: D3| { let (x, y, z, o) = (v(x), v(y), v(z), v(o)); M34([[x.x, y.x, z.x, o.x], [x.y, y.y, z.y, o.y], [x.z, y.z, z.z, o.z]]) }; let here = frame(f.x, f.y, f.z, o);
        let Some(s) = spots.map(|s| s[i]) else { return here }; let turn = order.iter().position(|&k| k == i).unwrap_or(0) as f64; let q = (sh.laid.clamp(0.0, 1.0) * 2.2 - 1.2 * turn / n).clamp(0.0, 1.0); let q = q * q * (3.0 - 2.0 * q); if q <= 0.0 { return here }
        let at = [s.x - sh.w * 0.5 + (s.sheet as f64 - last * 0.5) * (sh.w + 40.0), sh.t * 0.5, sh.h * 0.5 - s.y]; let there = if s.turned { frame([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], at) } else { frame([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0], at) }; if q >= 1.0 { return there }
        let ((p, r, _), (p1, r1, _)) = (crate::file::split(&here), crate::file::split(&there)); let c: f32 = (0..4).map(|k| r[k] * r1[k]).sum(); let q = q as f32; let mut r2 = [0.0f32; 4]; for k in 0..4 { r2[k] = r[k] * (1.0 - q) + r1[k] * q * c.signum() } let l = r2.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9); let [x, y, z, w] = r2.map(|x| x / l); let mut o = p.mix(p1, q); let r = M34([[1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w), o.x], [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w), o.y], [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y), o.z]]);
        // over the others, and never through the table
        let (lo, hi) = bounds(&b.parts); let low = [(lo[0], lo[1]), (lo[0], hi[1]), (hi[0], lo[1]), (hi[0], hi[1])].iter().map(|c| r.dir(v3(c.0 as f32, c.1 as f32, 0.0)).y).fold(f32::MAX, f32::min); o.y = o.y.max(sh.t as f32 - low) + (q * std::f32::consts::PI).sin() * tall as f32; let mut r = r; r.0[1][3] = o.y; r
    }).collect()
}

// ---- the drawing

/// A step of an outline: a straight line, or an arc of a circle given by its bulge (the tangent of a quarter of its angle).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step { pub to: P, pub bulge: f64 }
#[derive(Clone, Debug)]
pub enum Line { Circle(P, f64), Path(P, Vec<Step>) }
/// Many small sides that follow a circle become one arc, so that the machine moves in one go and the file stays clean.
pub fn trace(r: &[P]) -> Line {
    let tol = 0.012; let n = r.len(); let circle = |a: P, b: P, c: P| -> Option<(P, f64)> { let (bx, by, cx, cy) = (b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]); let d = 2.0 * (bx * cy - by * cx); if d.abs() < 1e-9 { return None } let (e, f) = (bx * bx + by * by, cx * cx + cy * cy); let u = [(cy * e - by * f) / d, (bx * f - cx * e) / d]; Some(([a[0] + u[0], a[1] + u[1]], u[0].hypot(u[1]))) };
    let on = |c: &(P, f64), p: P| ((p[0] - c.0[0]).hypot(p[1] - c.0[1]) - c.1).abs() < tol; let mid = |c: &(P, f64), a: P, b: P| on(c, [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]);
    if n >= 12 { if let Some(c) = circle(r[0], r[n / 3], r[2 * n / 3]) { let round: f64 = (0..n).map(|i| { let (a, b) = (r[i], r[(i + 1) % n]); let (u, v) = ([a[0] - c.0[0], a[1] - c.0[1]], [b[0] - c.0[0], b[1] - c.0[1]]); (u[0] * v[1] - u[1] * v[0]).atan2(u[0] * v[0] + u[1] * v[1]) }).sum(); /* once around, or it is only a sliver that a large circle would touch */ if round.abs() > 6.2 && r.iter().all(|&p| on(&c, p)) && (0..n).all(|i| mid(&c, r[i], r[(i + 1) % n])) { return Line::Circle(c.0, c.1) } } }
    // start at a corner, so that no arc is cut in two
    let ang = |i: usize| { let (a, b, c) = (r[(i + n - 1) % n], r[i], r[(i + 1) % n]); let (u, v) = ([b[0] - a[0], b[1] - a[1]], [c[0] - b[0], c[1] - b[1]]); (u[0] * v[1] - u[1] * v[0]).atan2(u[0] * v[0] + u[1] * v[1]).abs() }; let long = |i: usize| (r[(i + 1) % n][0] - r[i][0]).hypot(r[(i + 1) % n][1] - r[i][1]); let sharp = |i: usize| { let a = ang(i); if a > 0.4 { a } else { 0.0 } }; let from = (0..n).max_by(|&a, &b| sharp(a).total_cmp(&sharp(b)).then(long(a).total_cmp(&long(b)))).unwrap_or(0); let q = |i: usize| r[(from + i) % n];
    let mut o = vec![]; let mut i = 0; while i < n {
        let mut j = i + 1; let mut arc = None; if i + 4 <= n {
            // the angle from one point to the next around a centre: all of them turn the same way, and their sum is the arc
            let step = |c: &(P, f64), k: usize| { let (a, b) = (q(k), q(k + 1)); let (u, v) = ([a[0] - c.0[0], a[1] - c.0[1]], [b[0] - c.0[0], b[1] - c.0[1]]); (u[0] * v[1] - u[1] * v[0]).atan2(u[0] * v[0] + u[1] * v[1]) };
            let fits = |k: usize| -> Option<f64> { let c = circle(q(i), q((i + k) / 2), q(k))?; if c.1 > 5000.0 { return None } let mut sum = 0.0; let first = step(&c, i).signum(); for m in i..k { let w = step(&c, m); if w * first <= 0.0 || !on(&c, q(m)) || !mid(&c, q(m), q(m + 1)) { return None } sum += w } (sum.abs() < 6.0).then_some(sum) };
            let mut k = i + 4; while k <= n { match fits(k) { Some(w) => { arc = Some((w * 0.25).tan()); j = k; k += 1 } None => break } }
        }
        o.push(Step { to: q(j), bulge: arc.unwrap_or(0.0) }); i = j;
    } let l = Line::Path(q(0), o); if n > 6000 || apart(&l, r) < 0.05 { l } else { Line::Path(q(0), (1..=n).map(|i| Step { to: q(i), bulge: 0.0 }).collect()) }
}
/// The points of a line of the drawing, close enough together to follow its arcs.
pub fn walk(l: &Line) -> Vec<P> { match l { Line::Circle(c, r) => (0..720).map(|i| { let q = i as f64 / 720.0 * std::f64::consts::TAU; [c[0] + r * q.cos(), c[1] + r * q.sin()] }).collect(), Line::Path(a, s) => { let mut at = *a; let mut o = vec![]; for k in s { let w = 4.0 * k.bulge.atan(); let n = if k.bulge == 0.0 { 1 } else { ((w.abs() / 0.02).ceil() as usize).max(2) }; let (dx, dy) = (k.to[0] - at[0], k.to[1] - at[1]); let h = if k.bulge == 0.0 { 0.0 } else { (1.0 - k.bulge * k.bulge) / (4.0 * k.bulge) }; let c = [at[0] + dx * 0.5 - dy * h, at[1] + dy * 0.5 + dx * h]; for i in 0..n { if n == 1 { o.push(at) } else { let (z, y) = (w * i as f64 / n as f64).sin_cos(); let u = [at[0] - c[0], at[1] - c[1]]; o.push([c[0] + u[0] * y - u[1] * z, c[1] + u[0] * z + u[1] * y]) } } at = k.to } o } } }
/// How far a line of the drawing goes from the outline it stands for, at most: the surface between them for the length of the outline, and the farthest point.
pub fn apart(l: &Line, r: &[P]) -> f64 { let w = walk(l); let far = |a: &[P], b: &[P]| a.iter().map(|p| (0..b.len()).map(|i| { let (u, v) = (b[i], b[(i + 1) % b.len()]); let d = [v[0] - u[0], v[1] - u[1]]; let k = (((p[0] - u[0]) * d[0] + (p[1] - u[1]) * d[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-18)).clamp(0.0, 1.0); (p[0] - u[0] - d[0] * k).hypot(p[1] - u[1] - d[1] * k) }).fold(f64::MAX, f64::min)).fold(0.0, f64::max); far(&w, r).max(far(r, &w)) }
/// One sheet: what is engraved, then what is cut, the holes before the outlines that let the part fall.
#[derive(Clone, Debug, Default)]
pub struct Page { pub marks: Vec<Line>, pub cuts: Vec<Line> }
pub fn pages(boards: &[Board], sh: &Sheet) -> Res<Vec<Page>> {
    let spots = pack(boards, sh)?; let mut o: Vec<(Page, Vec<Line>)> = vec![(Page::default(), vec![]); spots.iter().map(|s| s.sheet + 1).max().unwrap_or(0)];
    for (b, s) in boards.iter().zip(&spots) {
        let put = |r: &[P]| -> Vec<P> { r.iter().map(|p| { let p = if s.turned { [-p[1], p[0]] } else { *p }; [p[0] + s.x, p[1] + s.y] }).collect() }; let page = &mut o[s.sheet]; for m in b.marks.iter().flatten() { page.0.marks.push(trace(&put(m))) }
        let wide = if sh.kerf > 0.0 { let mut v = vec![]; for p in &b.parts { v.extend(p.clone().outline(&OutlineStyle::new(sh.kerf * 0.5).line_join(LineJoin::Miter(0.2)))) } grid(v) } else { b.parts.clone() };
        for p in &wide { for (k, r) in p.iter().enumerate() { let l = trace(&put(r)); if k == 0 { page.1.push(l) } else { page.0.cuts.push(l) } } }
    }
    Ok(o.into_iter().map(|(mut p, out)| { p.cuts.extend(out); p }).collect())
}
/// How long the laser travels while it cuts, in millimetres.
pub fn length(p: &Page) -> f64 { p.cuts.iter().map(|l| match l { Line::Circle(_, r) => std::f64::consts::TAU * r, Line::Path(a, s) => { let mut at = *a; s.iter().map(|k| { let c = (k.to[0] - at[0]).hypot(k.to[1] - at[1]); at = k.to; if k.bulge == 0.0 { c } else { let q = k.bulge.abs().atan(); c * 2.0 * q / (2.0 * q).sin() } }).sum() } }).sum() }
/// The files of all the sheets, and what they hold in a few words.
pub struct Plan { pub sheets: Vec<(String, String)>, pub parts: usize, pub length: f64, pub sheet: Sheet }
pub fn plan(st: &crate::lang::Stage) -> Res<Plan> { let Some(sh) = st.sheet.filter(|_| !st.boards.is_empty()) else { return Err("there is nothing to cut here: a plan is made of lines like case 300 200 120 or board 200 100".into()) }; let p = pages(&st.boards, &sh)?; Ok(Plan { parts: st.boards.iter().map(|b| b.parts.len()).sum(), length: p.iter().map(length).sum(), sheets: p.iter().map(|p| (svg(p, &sh), dxf(p, &sh))).collect(), sheet: sh }) }
impl std::fmt::Display for Plan { fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { let (n, s) = (self.sheets.len(), &self.sheet); write!(f, "{} part{} on {n} sheet{} of {} x {} mm, {} mm thick, {:.1} m to cut", self.parts, if self.parts == 1 { "" } else { "s" }, if n == 1 { "" } else { "s" }, num(s.w), num(s.h), num(s.t), self.length / 1000.0) } }
fn num(v: f64) -> String { let s = format!("{v:.3}"); let s = s.trim_end_matches('0').trim_end_matches('.'); if s == "-0" { "0".into() } else { s.into() } }
/// The drawing for a browser, Inkscape, LightBurn or Illustrator: one unit is one millimetre, red is cut and blue is engraved.
pub fn svg(p: &Page, sh: &Sheet) -> String {
    let pt = |q: P| format!("{} {}", num(q[0]), num(sh.h - q[1])); let path = |l: &Line| match l { Line::Circle(c, r) => format!("<circle cx=\"{}\" cy=\"{}\" r=\"{}\"/>\n", num(c[0]), num(sh.h - c[1]), num(*r)), Line::Path(a, s) => format!("<path d=\"{}\"/>\n", d(*a, s, &pt)) };
    let mut o = format!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}mm\" height=\"{h}mm\" viewBox=\"0 0 {w} {h}\">\n<title>Phidias, {t} mm sheet</title>\n", w = num(sh.w), h = num(sh.h), t = num(sh.t));
    // the letters are engraved as one path, so that the inside of an O stays empty
    if !p.marks.is_empty() { o += "<g id=\"engrave\" fill=\"#0000ff\" fill-rule=\"evenodd\" stroke=\"none\">\n<path d=\""; o += &p.marks.iter().map(|l| match l { Line::Path(a, s) => d(*a, s, &pt), Line::Circle(c, r) => d([c[0] + r, c[1]], &[Step { to: [c[0] - r, c[1]], bulge: 1.0 }, Step { to: [c[0] + r, c[1]], bulge: 1.0 }], &pt) }).collect::<Vec<_>>().join(" "); o += "\"/>\n</g>\n" }
    o += "<g id=\"cut\" fill=\"none\" stroke=\"#ff0000\" stroke-width=\"0.1\">\n"; for l in &p.cuts { o += &path(l) } o + "</g>\n</svg>\n"
}
fn d(a: P, s: &[Step], pt: &dyn Fn(P) -> String) -> String { let mut o = format!("M{}", pt(a)); let mut at = a; for (i, k) in s.iter().enumerate() { if k.bulge == 0.0 { if i + 1 < s.len() || s.len() == 1 { o += &format!("L{}", pt(k.to)) } } else { let c = (k.to[0] - at[0]).hypot(k.to[1] - at[1]); let r = c * (1.0 + k.bulge * k.bulge) / (4.0 * k.bulge.abs()); o += &format!("A{r} {r} 0 {} {} {}", (k.bulge.abs() > 1.0) as u8, (k.bulge < 0.0) as u8, pt(k.to), r = num(r)) } at = k.to } o + "Z" }
/// The same for a machine shop, AutoCAD or Fusion: a DXF that every program since 1992 can read, in millimetres.
pub fn dxf(p: &Page, _sh: &Sheet) -> String {
    let mut o = String::from("0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1009\n9\n$INSUNITS\n70\n4\n9\n$MEASUREMENT\n70\n1\n0\nENDSEC\n0\nSECTION\n2\nTABLES\n0\nTABLE\n2\nLTYPE\n70\n1\n0\nLTYPE\n2\nCONTINUOUS\n70\n0\n3\nSolid line\n72\n65\n73\n0\n40\n0.0\n0\nENDTAB\n0\nTABLE\n2\nLAYER\n70\n2\n0\nLAYER\n2\nCUT\n70\n0\n62\n1\n6\nCONTINUOUS\n0\nLAYER\n2\nENGRAVE\n70\n0\n62\n5\n6\nCONTINUOUS\n0\nENDTAB\n0\nENDSEC\n0\nSECTION\n2\nENTITIES\n");
    let mut put = |l: &Line, layer: &str| match l {
        Line::Circle(c, r) => o += &format!("0\nCIRCLE\n8\n{layer}\n10\n{:.4}\n20\n{:.4}\n30\n0.0\n40\n{r:.4}\n", c[0], c[1]),
        // the bulge of a corner is the one of the side that leaves it, and the last side closes the outline
        Line::Path(a, s) => { o += &format!("0\nPOLYLINE\n8\n{layer}\n66\n1\n10\n0.0\n20\n0.0\n30\n0.0\n70\n1\n"); let mut at = *a; for k in s { o += &format!("0\nVERTEX\n8\n{layer}\n10\n{:.4}\n20\n{:.4}\n30\n0.0\n", at[0], at[1]); if k.bulge != 0.0 { o += &format!("42\n{:.6}\n", k.bulge) } at = k.to } o += &format!("0\nSEQEND\n8\n{layer}\n") } };
    for l in &p.marks { put(l, "ENGRAVE") } for l in &p.cuts { put(l, "CUT") } o + "0\nENDSEC\n0\nEOF\n"
}

#[cfg(test)]
mod tests {
    use super::*; use crate::world::World;
    fn stage(s: &str) -> crate::lang::Stage { World::new(s).unwrap_or_else(|e| panic!("{e}\n{s}")).stage(0.0).unwrap() }
    fn wood(b: &[Board]) -> f64 { b.iter().flat_map(|b| &b.parts).map(area).sum() }
    fn fits(s: &str) -> crate::lang::Stage { let st = stage(s); let t = st.sheet.unwrap().t; for (i, a) in st.boards.iter().enumerate() { assert_eq!(a.parts.len(), 1, "board {i} is in pieces\n{s}"); for (j, b) in st.boards.iter().enumerate().skip(i + 1) { let c = clash(a, b, t); assert!(c < 0.5, "{i} and {j} share {c} mm3\n{s}") } } st }
    /// The boards of a case never share matter, and together they are exactly the shell that was asked for: no gap in a corner or between two fingers.
    #[test] fn a_case_is_whole() {
        for (w, h, d) in [(300.0, 200.0, 120.0), (300.0, 300.0, 300.0), (81.3, 40.7, 63.1), (1200.0, 30.0, 700.0), (25.0, 25.0, 25.0)] { for t in [1.5, 3.0, 3.175, 6.35] { for (word, lids) in [("", 2.0), ("open", 1.0)] { for tabs in ["", "tabs 9"] {
            let st = fits(&format!("sheet {t} size 1300 1300 {tabs}\ncase {w} {h} {d} {word}")); let shell = w * h * d - (w - 2.0 * t) * (h - lids * t) * (d - 2.0 * t); let got = wood(&st.boards) * t; assert!((got - shell).abs() < 1.0, "{w} {h} {d} of {t} {word} {tabs}: {got} for {shell}");
        } } } }
    }
    #[test] fn shelves_and_slots_fit() {
        let st = fits("sheet 4 size 900 900\nboard 200 300 at -150 0 0 turn 0 90 0\nboard 200 300 at 150 0 0 turn 0 90 0\nrepeat 3 as i { board 296 180 flat at 0 i*120-130 0 }\nboard 180 296 at 40 0 0 turn 0 90 0\nboard 296 296 at 0 0 -92"); assert_eq!(st.boards.len(), 7);
        // a shelf ends on the sides: its tabs reach their far face and go no further
        let (lo, hi) = bounds(&st.boards[2].parts); assert!((lo[0] + 152.0).abs() < 1e-3 && (hi[0] - 152.0).abs() < 1e-3, "{lo:?} {hi:?}");
        fits("sheet 3\ncase 240 80 160 lid cells 4 3"); fits("sheet 3\ncase 240 80 160 inside open cells 5 1"); fits("sheet 3 play 0.1 tabs 12\ncase 240 80 160 open cells 2 2");
        // two that cross give half each, and one can go through a slot of the other
        let st = fits("sheet 3\nboard 200 100\nboard 150 100 turn 0 90 0"); assert!((wood(&st.boards) - (20000.0 + 15000.0 - 300.0)).abs() < 0.1); let st = fits("sheet 3\nboard 200 100\nboard 150 40 turn 0 90 0"); assert_eq!(st.boards[0].parts[0].len(), 2); assert_eq!(st.boards[1].parts[0].len(), 1);
        fits("sheet 3\ngroup at 40 7 3 turn 20 30 10 { case 120 90 60 cells 3 1 }");
    }
    /// What is shown covers all of the board and nothing else.
    #[test] fn faces_are_whole() {
        for (n, s) in [("flange", "sheet 8\nboard 70 { hole 26\nrepeat 8 as i { hole 5.5 at 53*cos(i*pi/4) 53*sin(i*pi/4) } }"), ("grid", "sheet 3\nboard 200 200 { repeat 100 as i { hole 6 at (i%10-4.5)*18 floor(i/10)*18-81 } }"), ("stars", "sheet 3\nboard 90 { repeat 60 as i { hole 1+i%3 at cos(i*2.4)*sqrt(i+3)*10 sin(i*2.4)*sqrt(i+3)*10 } }"), ("word", "sheet 3\nboard 300 100 { hole \"PYTHIA 1.3\" height 40 }"), ("case", "sheet 3\ncase 240 90 150 cells 5 4 { top { repeat 24 as i { hole 3 at cos(i*pi/12)*48 sin(i*pi/12)*48 } } }")] {
            for (k, b) in stage(s).boards.iter().enumerate() { for p in &b.parts { let q = crate::forms::seen(p); let want: f64 = q.iter().map(|r| turn(&r.iter().map(|p| [p[0] as f64, p[1] as f64]).collect::<Vec<_>>())).sum(); let all: Vec<_> = q.iter().flatten().collect(); let mut got = 0.0; for t in crate::geom::fill(&q) { let [a, b, c] = t.map(|i| all[i as usize]); let x = ((b[0] - a[0]) as f64 * (c[1] - a[1]) as f64 - (b[1] - a[1]) as f64 * (c[0] - a[0]) as f64) * 0.5; assert!(x > -1e-3, "{n} {k}: a triangle is upside down, {x}"); got += x } assert!((got - want).abs() < want * 1e-4, "{n} {k}: {got} for {want}"); } }
        }
    }
    /// No light comes through between two triangles, even seen from far away.
    #[test] fn no_cracks() {
        let mut w = World::new("sheet 3\ncase 240 90 150 { top { repeat 24 as i { hole 3 at cos(i*pi/12)*48 sin(i*pi/12)*48 }\nrepeat 12 as i { hole 3 at cos(i*pi/6)*34 sin(i*pi/6)*34 } } }").unwrap(); let top = w.stage(0.0).unwrap().boards[5].parts.clone(); let s = w.at(0.0, false).unwrap(); let eye = v3(247.0, 240.0, 398.0); let (mut n, mut miss) = (0, 0); let mut k = 1u32; let mut r = || { k = k.wrapping_mul(1664525).wrapping_add(1013904223); (k >> 8) as f32 / 16777216.0 };
        for _ in 0..400_000 { let p = [(r() as f64 - 0.5) * 239.0, (r() as f64 - 0.5) * 149.0]; if !has(&top, p) { continue } let to = v3(p[0] as f32, 45.0, -p[1] as f32); let d = to - eye; let far = d.len(); n += 1; /* the rounded rim of a hole is a little lower */ if s.hit(eye, d * (1.0 / far), f32::MAX, 0.0, true).is_none_or(|h| h.t > far + 12.0) { miss += 1 } } assert!(miss == 0, "{miss} of {n}");
    }
    #[test] fn holes_and_marks() {
        let st = fits("sheet 3\ncase 200 100 80 open {\n front { hole 10 at 50 0\n repeat 3 as i { hole 4 6 at i*20-60 20 turn 45 } }\n left { engrave \"OK\" height 20 } }"); assert_eq!(st.boards[0].parts[0].len(), 5); assert!(st.boards[0].parts[0].iter().any(|r| (turn(r) + 24.0).abs() < 1e-2)); let ink: f64 = st.boards[2].marks.iter().map(area).sum(); assert!(ink > 100.0 && ink < 600.0, "{ink}");
        for (s, want) in [("case 8 200 30", "too small"), ("board 200 100\nboard 200 100 at 0 0 1", "same place"), ("hole 10", "between the { } of a board"), ("case 100 100 100 { hole 5 }", "say on which side"), ("case 100 100 100 open { top { hole 5 } }", "this case is open"), ("board 100 100 { ball 2 }", "only takes hole, engrave and add"), ("board 100 100 scale 2", "real size"), ("board 100 100 { hole 100 }", "leave nothing"), ("board 100 100\nsheet 3", "before the boards"), ("sheet 3 size 600 400 laid 1\nboard 900 900", "does not fit on a sheet"), ("sheet 3 laid 1\nboard 4000 90", "does not fit on a sheet"), ("sheet 3 kref .1", "Did you mean kerf")] { let e = match World::new(s) { Err(e) => e, Ok(_) => panic!("{s} plays") }; assert!(e.contains(want), "{s}: {e}") }
    }
    /// Every line of every plan is the outline it stands for, whatever its curves: the scenes, letters, ovals, waves and hooks.
    #[test] fn curves_are_followed() {
        let mut all: Vec<Vec<P>> = vec![]; let mut take = |s: &str| for b in stage(s).boards.iter() { for p in b.parts.iter().chain(&b.marks) { all.extend(p.iter().cloned()); all.extend(p.clone().outline(&OutlineStyle::new(0.075).line_join(LineJoin::Miter(0.2))).into_iter().flatten()) } };
        take(include_str!("../scenes/stand.phi")); take(include_str!("../scenes/plates.phi")); take(include_str!("../scenes/box.phi")); take("board 400 100 { engrave \"Sphinx 0123456789 & Qg@\" height 30 }"); take("board \"M0 40C0 0 60 0 60 40S120 80 120 40L120 120Q60 90 0 120Z\""); take("board \"M10 0A40 25 20 1 1 9 0Z\" height 77"); take("board \"M0 0H50Q55 0 55 5V30Q55 35 50 35H30Q25 35 25 40T20 45H5Q0 45 0 40Z\"");
        for k in 0..60 { let f = k as f64; all.push((0..200).map(|i| { let a = i as f64 / 200.0 * std::f64::consts::TAU; let r = 30.0 + f * 0.4 * (a * (2 + k % 5) as f64).sin(); [snap(r * a.cos()), snap(r * a.sin() * (0.3 + f / 60.0))] }).collect()) }
        for k in 1..40 { let (w, f) = (0.001 * (k * k) as f64, k as f64); let mut v: Vec<P> = (0..12 + k).map(|i| [snap(i as f64 * 0.1 * f), snap(w * (i as f64 * 0.7).sin())]).collect(); v.push([snap(f), 5.0 * w + 0.001]); all.push(v) } // slivers, nearly flat
        let mut arcs = 0; for r in &all { for r in [r.clone(), r.iter().rev().cloned().collect()] { let l = trace(&r); let d = apart(&l, &r); assert!(d < 0.05, "{d} away: {l:?}"); let w = walk(&l); let (a, b) = if matches!(l, Line::Circle(..)) { (turn(&w).abs(), turn(&r).abs()) } else { (turn(&w), turn(&r)) }; assert!((a - b).abs() < 0.03 * r.windows(2).map(|p| (p[0][0] - p[1][0]).hypot(p[0][1] - p[1][1])).sum::<f64>().max(1.0), "{a} for {b}"); if let Line::Path(_, s) = l { arcs += s.iter().filter(|s| s.bulge != 0.0).count() } } } assert!(all.len() > 150 && arcs > 1000, "{} {arcs}", all.len());
    }
    #[test] fn a_sheet_is_chosen() { for (s, w) in [("case 300 300 300", 1300.0), ("board 40", 300.0), ("sheet 3\ncase 100 60 80 open", 300.0), ("sheet 3\ncase 160 90 110 open", 400.0), ("sheet 3 size 600 400\ncase 300 300 300", 600.0)] { let st = stage(s); let sh = st.sheet.unwrap(); assert_eq!(sh.w, w, "{s}"); assert!(plan(&st).unwrap().sheets.len() == if w == 600.0 { 6 } else { 1 }, "{s}") } }
    /// The parts stay on the sheet, apart from each other, and the line of the laser is outside of them by half its width.
    #[test] fn the_sheet_is_right() {
        let st = stage("sheet 3 size 500 420 kerf 0.2 margin 5\ncase 240 80 160 lid cells 4 3"); let sh = st.sheet.unwrap(); let p = pack(&st.boards, &sh).unwrap(); let boxes: Vec<(usize, P, P)> = st.boards.iter().zip(&p).map(|(b, s)| { let (lo, hi) = bounds(&b.parts); let (lo, hi) = if s.turned { ([-hi[1], lo[0]], [-lo[1], hi[0]]) } else { (lo, hi) }; (s.sheet, [lo[0] + s.x, lo[1] + s.y], [hi[0] + s.x, hi[1] + s.y]) }).collect();
        for (i, a) in boxes.iter().enumerate() { assert!(a.1[0] > 4.99 && a.1[1] > 4.99 && a.2[0] < 495.01 && a.2[1] < 415.01, "{a:?}"); for b in &boxes[i + 1..] { assert!(a.0 != b.0 || a.2[0] < b.1[0] - 4.99 || b.2[0] < a.1[0] - 4.99 || a.2[1] < b.1[1] - 4.99 || b.2[1] < a.1[1] - 4.99, "{a:?} {b:?}") } }
        let s = stage("sheet 3 size 300 200 kerf 0.2\nboard 100 60 { hole 10\nhole 20 8 round 4 at 30 0 }"); let g = pages(&s.boards, &s.sheet.unwrap()).unwrap(); assert_eq!(g.len(), 1); let c = &g[0].cuts; assert_eq!(c.len(), 3); let Line::Circle(m, r) = c[0].clone() else { panic!("{:?}", c[0]) }; assert!((r - 9.9).abs() < 0.012 && (m[0] - 54.0).abs() < 0.02, "{r} {m:?}"); let Line::Path(_, q) = &c[1] else { panic!() }; assert_eq!(q.iter().filter(|s| s.bulge != 0.0).count(), 2, "{q:?}"); assert_eq!(q.len(), 4); let Line::Path(a, q) = &c[2] else { panic!() }; assert_eq!(q.len(), 4); let w = q.iter().map(|s| s.to[0]).fold(a[0], f64::max) - q.iter().map(|s| s.to[0]).fold(a[0], f64::min); assert!((w - 100.2).abs() < 1e-3, "{w}");
    }
}
