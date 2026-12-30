//! The words on a picture of a page. A first network marks where the lines are, a second one reads each line, and the
//! place of every word on the page is kept, so that columns and tables can be put back together. All of it happens on the
//! processor of this computer.
#[cfg(feature = "get")] pub mod get;
mod lines;
pub mod page;
use lines::Quad;
use rayon::prelude::*;
use rten::{Model, RunOptions, ThreadPool};
use rten_tensor::{prelude::*, NdTensor};
use std::{path::Path, sync::{atomic::{AtomicUsize, Ordering}, Arc, Mutex}};

/// Red, green and blue, one byte each, line after line.
#[derive(Clone)] pub struct Picture { pub w: usize, pub h: usize, pub rgb: Vec<u8> }
/// A word, where it stands on the picture (in pixels, from the top left corner), and how sure the network was.
#[derive(Clone, Debug)] pub struct Word { pub text: String, pub x: f32, pub e: f32, /** the foot of its line */ pub y: f32, pub size: f32, pub line: u32, pub sure: f32, /** the least sure of its digits, 1 when it has none */ pub digit: f32 }

/// The files of the two networks, as they are named in the folder of the reader.
pub const FILES: [&str; 2] = ["lines.onnx", "words.onnx"];
/// What each answer of the second one stands for: 18,708 signs, one to a line.
const SIGNS: &str = include_str!("signs.txt");
/// The height of a line for the network that reads it.
const TALL: usize = 48;
/// How many guesses are kept for each step along a line.
const KEPT: usize = 5;

pub struct Reader { lines: Model, words: Model, /** what each number stands for; the first one is nothing */ signs: Vec<String> }
struct Step { best: [(u16, f32); KEPT] }
/// A line as it was read: for each step, the best guesses.
struct Read { quad: Quad, steps: Vec<Step>, /** the line as it was cut out, without its colours */ grey: Vec<u8>, wide: usize }

impl Reader {
    pub fn open(dir: &Path) -> Result<Reader, String> {
        let get = |f: &str| Model::load_file(dir.join(f)).map_err(|e| format!("{}: {e}", dir.join(f).display())); let (lines, words) = (get(FILES[0])?, get(FILES[1])?);
        let mut signs = vec![String::new()]; signs.extend(SIGNS.split('\n').map(|s| s.trim_end_matches('\r').to_string())); signs.push(" ".into()); Ok(Reader { lines, words, signs })
    }
    pub fn here(dir: &Path) -> bool { FILES.iter().all(|f| dir.join(f).is_file()) }

    /// Every word of the picture, line by line. The page can lie on its side, or be a little askew.
    pub fn read(&self, p: &Picture) -> Result<Vec<Word>, String> {
        if p.w < 8 || p.h < 8 || p.rgb.len() != p.w * p.h * 3 { return Ok(vec![]) } let quads = self.find(p)?; if quads.is_empty() { return Ok(vec![]) }
        // lines that stand up: the page lies on its side
        let up: f32 = quads.iter().filter(|q| q.high > q.wide * 1.6).map(|q| q.high).sum(); let flat: f32 = quads.iter().filter(|q| q.wide > q.high * 1.6).map(|q| q.wide).sum();
        if up > flat * 1.5 { let (a, b) = (p.turned(1), p.turned(3)); let (qa, qb) = (self.find(&a)?, self.find(&b)?); let (ra, rb) = (self.sample(&a, &qa)?, self.sample(&b, &qb)?); return if ra >= rb { self.words(&a, qa) } else { self.words(&b, qb) } }
        let sure = self.sample(p, &quads)?; if sure < 0.8 && quads.len() > 2 { let o = p.turned(2); let q = self.find(&o)?; if self.sample(&o, &q)? > sure + 0.08 { return self.words(&o, q) } }
        self.words(p, quads)
    }
    /// How sure it is of the longest lines.
    fn sample(&self, p: &Picture, q: &[Quad]) -> Result<f32, String> { let mut l: Vec<&Quad> = q.iter().filter(|q| q.wide > q.high * 2.0).collect(); l.sort_by(|a, b| (b.wide / b.high).total_cmp(&(a.wide / a.high))); l.truncate(6); let l: Vec<Quad> = l.into_iter().cloned().collect(); let r = self.all(p, &l)?; let (mut n, mut s) = (0, 0.0); for r in &r { for x in &r.steps { if x.best[0].0 != 0 { n += 1; s += x.best[0].1 } } } Ok(if n == 0 { 0.0 } else { s / n as f32 }) }

    fn find(&self, p: &Picture) -> Result<Vec<Quad>, String> {
        let long = p.w.max(p.h) as f32; let k = (1600.0 / long).min(1.0).max((64.0 / p.w.min(p.h) as f32).min(4.0)); let fit = |n: usize| (((n as f32 * k) / 32.0).round() as usize).max(2) * 32; let (w, h) = (fit(p.w), fit(p.h)); let s = p.scaled(w, h);
        // the numbers it was taught with
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406]; const DEV: [f32; 3] = [0.229, 0.224, 0.225]; let x = NdTensor::<f32, 4>::from_fn([1, 3, h, w], |[_, c, y, x]| (s.rgb[(y * w + x) * 3 + (2 - c)] as f32 / 255.0 - MEAN[c]) / DEV[c]);
        let o = self.lines.run_one(x.view().into(), None).map_err(|e| e.to_string())?; let m: NdTensor<f32, 4> = o.try_into().map_err(|_| "the network answered something else")?; let m: Vec<f32> = m.iter().copied().collect(); if m.len() != w * h { return Err("the network answered something else".into()) }
        Ok(lines::quads(&m, w, h).into_iter().map(|q| q.stretched(p.w as f32 / w as f32, p.h as f32 / h as f32)).collect())
    }
    /// Every line, several at once and each one on a single thread: they are too short to be shared out.
    fn all(&self, p: &Picture, quads: &[Quad]) -> Result<Vec<Read>, String> {
        let n = std::thread::available_parallelism().map_or(2, |n| n.get()).min(quads.len()).max(1); let mut order: Vec<usize> = (0..quads.len()).collect(); order.sort_by(|a, b| (quads[*b].wide / quads[*b].high).total_cmp(&(quads[*a].wide / quads[*a].high)));
        let (next, out, bad) = (AtomicUsize::new(0), Mutex::new((0..quads.len()).map(|_| None).collect::<Vec<Option<Read>>>()), Mutex::new(None));
        std::thread::scope(|s| for _ in 0..n { s.spawn(|| { let o = RunOptions::default().with_thread_pool(Some(Arc::new(ThreadPool::with_num_threads(1)))); loop { let Some(i) = order.get(next.fetch_add(1, Ordering::Relaxed)) else { break }; match self.line(p, &quads[*i], &o) { Ok(r) => out.lock().unwrap()[*i] = Some(r), Err(e) => { *bad.lock().unwrap() = Some(e); break } } } }); });
        if let Some(e) = bad.into_inner().unwrap() { return Err(e) } Ok(out.into_inner().unwrap().into_iter().flatten().collect())
    }
    fn line(&self, p: &Picture, q: &Quad, o: &RunOptions) -> Result<Read, String> {
        let wide = ((q.wide / q.high * TALL as f32).round() as usize).clamp(16, 4000); let s = p.cut(q, wide, TALL); let x = NdTensor::<f32, 4>::from_fn([1, 3, TALL, wide], |[_, c, y, x]| s.rgb[(y * wide + x) * 3 + (2 - c)] as f32 / 127.5 - 1.0);
        let o = self.words.run_one(x.view().into(), Some(o.clone())).map_err(|e| e.to_string())?; let m: NdTensor<f32, 3> = o.try_into().map_err(|_| "the network answered something else")?; let n = m.size(2).min(self.signs.len()); let mut steps = Vec::with_capacity(m.size(1));
        for t in 0..m.size(1) { let mut best = [(0u16, 0f32); KEPT]; for c in 0..n { let v = m[[0, t, c]]; if v > best[KEPT - 1].1 { let i = best.iter().position(|b| v > b.1).unwrap(); best.copy_within(i..KEPT - 1, i + 1); best[i] = (c as u16, v) } } steps.push(Step { best }) }
        Ok(Read { quad: q.clone(), steps, grey: s.rgb.chunks_exact(3).map(|p| ((p[0] as u32 * 3 + p[1] as u32 * 6 + p[2] as u32) / 10) as u8).collect(), wide })
    }
    fn words(&self, p: &Picture, quads: Vec<Quad>) -> Result<Vec<Word>, String> {
        let read = self.all(p, &quads)?;
        // on a page in Latin letters, a sign of another script is a mistake: the next guess is taken
        let (mut latin, mut far) = (0, 0); for r in &read { for s in &r.steps { let c = &self.signs[s.best[0].0 as usize]; if c.chars().any(|c| c.is_ascii_alphanumeric()) { latin += 1 } else if c.chars().any(|c| other(c)) { far += 1 } } } let plain = far * 10 < latin;
        // where hardly any letter has an accent, one that has is a speck of dust
        let accents = read.iter().flat_map(|r| &r.steps).filter(|s| bare(&self.signs[s.best[0].0 as usize]).is_some()).count(); let bald = plain && accents * 150 < latin;
        // how much the page leans
        let mut lean: Vec<f32> = read.iter().filter(|r| r.quad.wide > r.quad.high * 5.0).map(|r| r.quad.angle).collect(); lean.sort_by(f32::total_cmp); let a = lean.get(lean.len() / 2).copied().unwrap_or(0.0); let (c, s) = (a.cos(), a.sin());
        let mut out = vec![]; for (i, r) in read.iter().enumerate() { let q = &r.quad; let at = |f: f32| { let d = (f - 0.5) * q.wide; let (x, y) = (q.x + d * q.angle.cos() - q.high * 0.28 * -q.angle.sin(), q.y + d * q.angle.sin() + q.high * 0.28 * q.angle.cos()); (x * c + y * s, y * c - x * s) };
            for (t, from, to, sure, digit) in self.said(r, plain, bald) { let (x, y) = at(from); let (e, _) = at(to); out.push(Word { text: t, x, e, y, size: q.high * 0.72, line: i as u32, sure, digit }) } }
        // an old typewriter has no key for 1: it is written with the letter l
        let typed = out.iter().any(|w: &Word| w.text.as_bytes().windows(3).any(|b| b[1] == b'l' && b[0].is_ascii_digit() && b[2].is_ascii_digit() || b[0] == b'l' && b[1].is_ascii_digit() && b[2].is_ascii_digit())); for w in &mut out { w.text = ones(&w.text, typed) } Ok(out)
    }
    /// The words of a line, with the part of it that each one takes.
    fn said(&self, r: &Read, plain: bool, bald: bool) -> Vec<(String, f32, f32, f32, f32)> {
        let n = r.steps.len() as f32; let mut signs: Vec<(&str, usize, usize, f32)> = vec![]; let mut last = 0u16;
        for (t, s) in r.steps.iter().enumerate() { let (mut c, mut v) = s.best.iter().copied().find(|(c, v)| *v > 0.02 && !(plain && self.signs[*c as usize].chars().any(other))).unwrap_or(s.best[0]); if bald { if let Some(b) = bare(&self.signs[c as usize]) { if let Some(x) = s.best.iter().find(|x| x.1 > 0.15 * v && self.signs[x.0 as usize].starts_with(b)) { (c, v) = *x } } } if c != 0 && c != last { signs.push((&self.signs[c as usize], t, t + 1, v)) } else if c != 0 { if let Some(l) = signs.last_mut() { l.2 = t + 1; l.3 = l.3.max(v) } } last = c }
        // the sign of a degree looks like a zero that stands too high
        for i in 1..signs.len() { if signs[i].0 != "0" || !signs[i - 1].0.starts_with(|c: char| c.is_ascii_digit()) || signs.get(i + 1).is_some_and(|s| s.0.starts_with(|c: char| c.is_ascii_digit())) { continue } if let (Some(a), Some(b)) = (r.ink(signs[i - 1].1), r.ink(signs[i].1)) { let tall = a.1 as f32 - a.0 as f32; let small = b.1 as f32 - b.0 as f32; if tall > 14.0 && a.1 as f32 - b.1 as f32 > 0.34 * tall && small < 0.78 * tall && small > 3.0 { signs[i].0 = "°" } } }
        let mut out: Vec<(String, f32, f32, f32, usize, f32)> = vec![]; let mut open = false; for (c, a, b, v) in signs { if c.trim().is_empty() { open = false; continue } if !open { out.push((String::new(), a as f32 / n, 0.0, 0.0, 0, 1.0)); open = true } let w = out.last_mut().unwrap(); w.0 += c; w.2 = b as f32 / n; w.3 += v; w.4 += 1; if c.bytes().all(|c| c.is_ascii_digit()) { w.5 = w.5.min(v) } }
        let _ = r.wide; let mut out: Vec<(String, f32, f32, f32, f32)> = out.into_iter().map(|w| (w.0, w.1, w.2, w.3 / w.4 as f32, w.5)).filter(|w| w.3 > 0.45).collect(); // "0. E. Meinzer" has no zero in his name
        for i in 0..out.len() { if out[i].0 == "0." && out.get(i + 1).is_some_and(|n| n.0.starts_with(|c: char| c.is_ascii_uppercase())) { out[i].0 = "O.".into() } } out
    }
}
impl Read {
    /// From where to where there is ink around a step.
    fn ink(&self, t: usize) -> Option<(usize, usize)> { let (lo, hi) = self.grey.iter().fold((255u8, 0u8), |a, g| (a.0.min(*g), a.1.max(*g))); if hi - lo < 40 { return None } let mid = lo + ((hi - lo) as u32 * 78 / 100) as u8; let x = ((t as f32 + 0.5) * self.wide as f32 / self.steps.len() as f32) as usize; let (a, b) = (x.saturating_sub(4), (x + 5).min(self.wide)); let on = |y: &usize| (a..b).any(|x| self.grey[*y * self.wide + x] < mid); Some(((0..TALL).find(on)?, (0..TALL).rev().find(on)?)) }
}
/// The letter under an accent.
fn bare(s: &str) -> Option<char> { let c = s.chars().next()?; Some(match c { 'à'..='å' | 'ā' | 'ă' | 'ą' => 'a', 'ç' | 'ć' | 'č' => 'c', 'è'..='ë' | 'ē' | 'ė' | 'ę' | 'ě' => 'e', 'ì'..='ï' | 'ī' | 'ı' => 'i', 'ñ' | 'ń' => 'n', 'ò'..='ö' | 'ø' | 'ō' | 'ő' => 'o', 'ù'..='ü' | 'ū' | 'ů' => 'u', 'ý' | 'ÿ' => 'y', 'ł' => 'l', 'ķ' => 'k', 'ş' | 'š' | 'ś' => 's', 'ž' | 'ż' | 'ź' => 'z', 'À'..='Å' => 'A', 'È'..='Ë' => 'E', 'Ì'..='Ï' => 'I', 'Ò'..='Ö' => 'O', 'Ù'..='Ü' => 'U', 'Ç' => 'C', 'Ñ' => 'N', _ => return None }) }
/// A script that a page in English, French or German has no use for.
fn other(c: char) -> bool { matches!(c, '\u{0100}'..='\u{0151}' | '\u{0154}'..='\u{017f}' | '\u{0370}'..='\u{0379}' | '\u{0400}'..='\u{1cff}' | '\u{2e80}'..='\u{fffd}') && !matches!(c, '\u{fb00}'..='\u{fb06}') }
/// "l9l2" is 1912, "193l." is 1931, and "ll" alone is 11. "Al2O3" stays what it is.
fn ones(w: &str, typed: bool) -> String {
    if w.trim_end_matches([',', '.', ';', ')']) == "ll" { return w.replace('l', "1") }
    let c: Vec<char> = w.chars().collect(); let digits = c.iter().filter(|c| c.is_ascii_digit()).count(); let t = w.trim_matches(|c: char| !c.is_alphanumeric()); if digits == 0 { return if typed && (t == "l" || t == "ll") { w.replace('l', "1") } else { w.into() } }
    let mut o = c.clone(); let number = |o: &[char], i: Option<usize>| i.and_then(|i| o.get(i)).is_some_and(char::is_ascii_digit); let edge = |o: &[char], i: Option<usize>| i.map_or(true, |i| o.get(i).map_or(true, |c| !c.is_alphanumeric()));
    for _ in 0..3 { for i in 0..o.len() { let one = matches!(o[i], 'l' | 'I' | 'i' | '|'); let zero = matches!(o[i], 'O' | 'o'); if !one && !zero { continue } // "Al2O3" has letters of its own
        let (mut x, mut y) = (i, i); while x > 0 && o[x - 1].is_alphanumeric() { x -= 1 } while y + 1 < o.len() && o[y + 1].is_alphanumeric() { y += 1 } if o[x..=y].iter().any(|c| c.is_alphabetic() && !matches!(c, 'l' | 'I' | 'i' | 'O' | 'o')) { continue }
        let (a, b) = (i.checked_sub(1), Some(i + 1)); let (na, nb, ea, eb) = (number(&o, a), number(&o, b) || matches!(o.get(i + 1), Some(',' | '.')) && number(&o, Some(i + 2)), edge(&o, a), edge(&o, b)); if na && nb || ea && nb && (digits > 1 || typed) || na && eb && typed && o[i] != 'i' { o[i] = if one { '1' } else { '0' } } } } o.into_iter().collect()
}

impl Picture {
    /// By quarters of a turn, to the right.
    fn turned(&self, k: usize) -> Picture { let (w, h) = if k % 2 == 1 { (self.h, self.w) } else { (self.w, self.h) }; let mut rgb = vec![0; self.rgb.len()]; for y in 0..h { for x in 0..w { let (a, b) = match k { 1 => (y, self.h - 1 - x), 2 => (self.w - 1 - x, self.h - 1 - y), _ => (self.w - 1 - y, x) }; let (i, j) = ((y * w + x) * 3, (b * self.w + a) * 3); rgb[i..i + 3].copy_from_slice(&self.rgb[j..j + 3]) } } Picture { w, h, rgb } }
    /// Smaller, each point being the mean of the ones it covers; or larger.
    fn scaled(&self, w: usize, h: usize) -> Picture {
        if w == self.w && h == self.h { return self.clone() } let (kx, ky) = (self.w as f32 / w as f32, self.h as f32 / h as f32);
        let part = |n: usize, k: f32, most: usize| -> Vec<Vec<(usize, f32)>> { (0..n).map(|i| { let (c, r) = ((i as f32 + 0.5) * k - 0.5, k.max(1.0)); let (a, b) = ((c - r).ceil().max(0.0) as usize, ((c + r).floor() as usize).min(most - 1)); let v: Vec<(usize, f32)> = (a..=b.max(a)).map(|j| (j.min(most - 1), (1.0 - (j as f32 - c).abs() / r).max(0.0))).collect(); let s: f32 = v.iter().map(|x| x.1).sum(); if s <= 0.0 { vec![(a.min(most - 1), 1.0)] } else { v.into_iter().map(|x| (x.0, x.1 / s)).collect() } }).collect() };
        let (px, py) = (part(w, kx, self.w), part(h, ky, self.h)); let mut mid = vec![0f32; w * self.h * 3]; mid.par_chunks_mut(w * 3).enumerate().for_each(|(y, o)| for (x, l) in px.iter().enumerate() { for (j, f) in l { let i = (y * self.w + j) * 3; for c in 0..3 { o[x * 3 + c] += self.rgb[i + c] as f32 * f } } });
        let mut rgb = vec![0u8; w * h * 3]; rgb.par_chunks_mut(w * 3).enumerate().for_each(|(y, o)| { let mut t = vec![0f32; w * 3]; for (j, f) in &py[y] { for (a, b) in t.iter_mut().zip(&mid[j * w * 3..(j + 1) * w * 3]) { *a += b * f } } for (a, b) in o.iter_mut().zip(t) { *a = b.round().clamp(0.0, 255.0) as u8 } }); Picture { w, h, rgb }
    }
    /// A line of the page, laid flat.
    fn cut(&self, q: &Quad, w: usize, h: usize) -> Picture {
        // when it has to be made much smaller, several points are taken for each one
        let k = (q.high / h as f32).ceil().clamp(1.0, 6.0) as usize; let (c, s) = (q.angle.cos(), q.angle.sin()); let mut rgb = vec![0u8; w * h * 3]; let at = |x: f32, y: f32, o: &mut [f32; 3]| { let (x, y) = (x.clamp(0.0, self.w as f32 - 1.001), y.clamp(0.0, self.h as f32 - 1.001)); let (a, b) = (x as usize, y as usize); let (fx, fy) = (x - a as f32, y - b as f32); let (a2, b2) = ((a + 1).min(self.w - 1), (b + 1).min(self.h - 1)); for i in 0..3 { let p = |x: usize, y: usize| self.rgb[(y * self.w + x) * 3 + i] as f32; o[i] += (p(a, b) * (1.0 - fx) + p(a2, b) * fx) * (1.0 - fy) + (p(a, b2) * (1.0 - fx) + p(a2, b2) * fx) * fy } };
        for y in 0..h { for x in 0..w { let mut o = [0f32; 3]; for j in 0..k { for i in 0..k { let u = ((x as f32 + (i as f32 + 0.5) / k as f32) / w as f32 - 0.5) * q.wide; let v = ((y as f32 + (j as f32 + 0.5) / k as f32) / h as f32 - 0.5) * q.high; at(q.x + u * c - v * s - 0.5, q.y + u * s + v * c - 0.5, &mut o) } } for i in 0..3 { rgb[(y * w + x) * 3 + i] = (o[i] / (k * k) as f32).round() as u8 } } }
        Picture { w, h, rgb }
    }
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn the_signs_are_all_there() { let l: Vec<&str> = SIGNS.split('\n').collect(); assert_eq!(l.len(), 18_708); assert!(l.iter().take(94).all(|s| s.trim_end_matches('\r').chars().count() == 1)) }
    #[test] fn an_old_typewriter_has_no_1() { for (a, b, typed) in [("l9l2", "1912", false), ("193l.", "1931.", true), ("ll", "11", false), ("l,204", "1,204", false), ("Al2O3", "Al2O3", true), ("5O6", "506", false), ("will", "will", true), ("5l", "5l", false), ("O", "O", true)] { assert_eq!(ones(a, typed), b) } }
    #[test] fn a_line_is_found_where_it_stands() { let (w, h) = (200, 60); let mut m = vec![0.0; w * h]; for y in 20..30 { for x in 30..170 { m[y * w + x] = 0.9 } } let q = lines::quads(&m, w, h); assert_eq!(q.len(), 1); assert!((q[0].x - 100.0).abs() < 1.5 && (q[0].y - 25.0).abs() < 1.5 && q[0].angle.abs() < 0.01 && q[0].wide > 145.0 && q[0].high > 18.0, "{:?}", q[0]) }
    #[test] fn a_picture_turned_four_times_is_itself() { let p = Picture { w: 3, h: 2, rgb: (0..18).collect() }; let mut q = p.clone(); for _ in 0..4 { q = q.turned(1) } assert_eq!((q.w, q.h, &q.rgb), (3, 2, &p.rgb)); assert_eq!(p.turned(3).turned(1).rgb, p.rgb); assert_eq!(p.turned(1).turned(1).rgb, p.turned(2).rgb) }
}
