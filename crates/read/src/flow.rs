//! From letters on a page to sentences in the order a person reads them. A .pdf only says where each letter stands:
//! the spaces, the lines, the columns, the paragraphs and the titles are found again here.
use crate::page::Letter;
use std::collections::{HashMap, HashSet};
use unicode_normalization::UnicodeNormalization;

/// A paragraph, or a table with a row on each line, and how it looked.
#[derive(Clone, Debug)] pub struct Para { pub text: String, pub size: f32, pub bold: bool, pub table: bool }
/// A piece of a line without a large hole in it.
#[derive(Clone, Debug)] struct Seg { x: f32, e: f32, y: f32, size: f32, bold: bool, row: usize, text: String, apart: bool }

fn accent(t: &str) -> Option<char> { let mut c = t.chars(); let a = match c.next()? { '´' | '\u{301}' => '\u{301}', '`' | '\u{300}' => '\u{300}', 'ˆ' | '\u{302}' => '\u{302}', '¨' | '\u{308}' => '\u{308}', '˜' | '\u{303}' => '\u{303}', 'ˇ' => '\u{30c}', '¸' | '\u{327}' => '\u{327}', '˚' | '\u{30a}' => '\u{30a}', '˘' => '\u{306}', '¯' => '\u{304}', '˙' => '\u{307}', '˝' => '\u{30b}', '˛' => '\u{328}', _ => return None }; c.next().is_none().then_some(a) }
fn blank(t: &str) -> bool { t.chars().all(|c| c.is_whitespace() || c == '\u{a0}' || c == '\u{200b}') }

/// Text as people type it: whole letters, no joined ones, plain spaces.
pub fn plain(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.nfc() { match c { '\u{fb00}' => o += "ff", '\u{fb01}' => o += "fi", '\u{fb02}' => o += "fl", '\u{fb03}' => o += "ffi", '\u{fb04}' => o += "ffl", '\u{fb05}' | '\u{fb06}' => o += "st", '\u{ad}' | '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}' | '\u{feff}' => {} '\u{a0}' | '\u{2000}'..='\u{200a}' | '\u{202f}' | '\u{3000}' | '\t' | '\r' => o.push(' '), c if c.is_control() && c != '\n' => {} c => o.push(c) } }
    o
}

pub fn read(mut ls: Vec<Letter>) -> Vec<Para> {
    ls.retain(|l| l.x.abs() < 1e6 && l.y.abs() < 1e6 && l.e.is_finite()); if ls.is_empty() { return vec![] }
    // the main direction of the page first, then whatever runs another way: a margin note, a stamp across the page
    let mut ways: HashMap<i16, Vec<Letter>> = HashMap::new(); for l in ls { ways.entry(l.turn).or_default().push(l) } let mut ways: Vec<_> = ways.into_iter().collect(); ways.sort_by_key(|w| (std::cmp::Reverse(w.1.len()), w.0));
    ways.into_iter().take(12).flat_map(|w| way(w.1)).collect()
}

fn way(ls: Vec<Letter>) -> Vec<Para> {
    let ls = once(ls); let mut segs = lines(ls); segs.retain(|s| !s.text.is_empty()); numbered(&mut segs); if segs.is_empty() { return vec![] }
    let mut order: Vec<Vec<Seg>> = vec![]; columns(segs, 0, &mut order);
    let mut out: Vec<Para> = vec![]; for r in order { for p in paragraphs(r) { // a sentence that goes on at the top of the next column
        match out.last_mut() { Some(q) if !q.table && !p.table && (q.size - p.size).abs() < 0.3 && q.bold == p.bold && q.text.len() > 60 && !q.text.ends_with(['.', '!', '?', ':', ';', '"', '”', '»']) && p.text.starts_with(|c: char| c.is_lowercase()) => join(&mut q.text, &p.text), _ => out.push(p) } } } out
}
/// The lines of a draft, of a law, of a patent are often numbered in the margin: 1, 2, 3 down the page, and not a word of it to read.
fn numbered(segs: &mut Vec<Seg>) {
    for right in [true, false] {
        let mut v: Vec<(f32, f32, u32)> = segs.iter().filter_map(|s| Some((if right { s.x } else { s.e }, s.y, s.text.parse::<u32>().ok().filter(|n| *n < 1000)?))).collect(); if v.len() < 8 { return } v.sort_by(|a, b| a.0.total_cmp(&b.0)); let edge = v[v.len() / 2].0; v.retain(|x| (x.0 - edge).abs() < 14.0); v.sort_by(|a, b| b.1.total_cmp(&a.1));
        let next = v.windows(2).filter(|w| w[1].2 == w[0].2 + 1 || w[1].2 == w[0].2 + 5).count(); if v.len() < 8 || next * 10 < v.len() * 7 { continue } // the wells of a table are numbered too, but not on every line
        let (hi, lo) = (v[0].1, v[v.len() - 1].1); let within = segs.iter().filter(|s| s.y <= hi + 1.0 && s.y >= lo - 1.0).map(|s| s.row).collect::<HashSet<_>>().len(); let one = v.windows(2).filter(|w| w[1].2 == w[0].2 + 1).count() * 2 > v.len(); if one && v.len() * 10 < within * 8 { continue } let apart = segs.iter().filter(|s| if right { s.e > edge - 2.0 && s.x < edge - 2.0 } else { s.x < edge + 2.0 && s.e > edge + 2.0 }).count(); if apart * 6 > segs.len() { continue }
        let far = segs.iter().filter(|s| if right { s.x > edge + 20.0 } else { s.e < edge - 20.0 }).count(); if far > 2 { continue } segs.retain(|s| if right { s.x < edge - 14.0 } else { s.e > edge + 2.0 || s.text.chars().count() > 5 }); return
    }
}
/// Bold drawn by printing twice, shadows: each letter counts once.
fn once(ls: Vec<Letter>) -> Vec<Letter> {
    let mut seen: HashMap<(u64, i32, i32), (f32, f32)> = HashMap::new(); let mut out = Vec::with_capacity(ls.len());
    for l in ls {
        if blank(&l.t) { out.push(l); continue } let k = l.t.bytes().fold(0u64, |h, b| h.wrapping_mul(131).wrapping_add(b as u64 + 1)); let g = (l.size * 0.1).max(0.1); let (x, y) = ((l.x / g).floor() as i32, (l.y / g).floor() as i32);
        if (-1..=1).any(|i| (-1..=1).any(|j| seen.get(&(k, x + i, y + j)).map_or(false, |p| (p.0 - l.x).abs() < g && (p.1 - l.y).abs() < g))) { continue } seen.insert((k, x, y), (l.x, l.y)); out.push(l)
    }
    out
}

/// Letters written one after the other, then put side by side on the lines of the page.
fn lines(ls: Vec<Letter>) -> Vec<Seg> {
    let mut runs: Vec<Vec<Letter>> = vec![];
    for l in ls {
        if let Some(r) = runs.last_mut() { let p = r.last().unwrap(); let z = p.size.max(l.size); let gap = l.x - p.e; if (l.y - p.y).abs() < 0.12 * z && gap > -0.6 * z && gap < 0.9 * z && l.x > r[0].x - 0.3 * z || (l.x - p.x).abs() < 0.8 * z && (l.y - p.y).abs() < 0.4 * z && (accent(&l.t).is_some() || accent(&p.t).is_some()) { r.push(l); continue } }
        runs.push(vec![l])
    }
    runs.retain(|r| r.iter().any(|l| !blank(&l.t))); let top = |r: &Vec<Letter>| r.iter().find(|l| !blank(&l.t)).map(|l| (l.y, l.size)).unwrap();
    runs.sort_by(|a, b| top(b).0.total_cmp(&top(a).0)); let mut rows: Vec<(f32, f32, Vec<Vec<Letter>>)> = vec![];
    for r in runs { let (y, z) = top(&r); match rows.last_mut() { Some(w) if (w.0 - y).abs() < 0.42 * z.max(w.1) => { if z > w.1 { w.0 = y; w.1 = z } w.2.push(r) } _ => rows.push((y, z, vec![r])) } }
    let mut all: Vec<(usize, Vec<Letter>)> = vec![];
    for (i, (_, _, mut rs)) in rows.into_iter().enumerate() {
        rs.sort_by(|a, b| a[0].x.total_cmp(&b[0].x)); let mut cur: Vec<Letter> = vec![]; let mut end = f32::MIN;
        for l in rs.into_iter().flatten() {
            if blank(&l.t) { if !cur.is_empty() { cur.push(l) } continue } if !cur.is_empty() && l.x - end > 1.25 * l.size.max(cur[0].size) { all.push((i, std::mem::take(&mut cur))); end = f32::MIN } end = end.max(l.e); cur.push(l)
        }
        if !cur.is_empty() { all.push((i, cur)) }
    }
    // in a table a cell can be so full that it nearly touches the next one: the rows around it say where that one starts
    let mut starts: Vec<f32> = all.windows(2).filter(|w| w[0].0 == w[1].0).map(|w| w[1].1[0].x).collect(); starts.sort_by(f32::total_cmp); let col = |x: f32| starts.partition_point(|s| *s < x + 0.7) - starts.partition_point(|s| *s < x - 0.7) > 2; let mut out = vec![];
    for (i, ls) in all { let mut cur: Vec<Letter> = vec![]; let mut end = f32::MAX; for l in ls { if !blank(&l.t) { if l.x - end > 0.45 * l.size && col(l.x) { out.push(seg(std::mem::take(&mut cur), i)) } end = l.e } cur.push(l) } if cur.iter().any(|l| !blank(&l.t)) { out.push(seg(cur, i)) } }
    out
}
/// The words of a piece of a line. A space is one that was written, or a hole wider than the ones between its letters.
fn seg(ls: Vec<Letter>, row: usize) -> Seg {
    let ink: Vec<&Letter> = ls.iter().filter(|l| !blank(&l.t)).collect(); let (x, e) = ink.iter().fold((f32::MAX, f32::MIN), |(a, b), l| (a.min(l.x), b.max(l.e)));
    let mut z: Vec<f32> = ink.iter().map(|l| l.size).collect(); z.sort_by(f32::total_cmp); let size = z[z.len() / 2]; let y = ink.iter().find(|l| l.size >= size * 0.98).map_or(ink[0].y, |l| l.y); let bold = ink.iter().filter(|l| l.bold).count() * 10 > ink.len() * 8;
    let mut gaps: Vec<f32> = ink.windows(2).filter(|w| &*w[0].t != "." && &*w[1].t != ".").map(|w| (w[1].x - w[0].e) / w[1].size.max(w[0].size)).collect(); gaps.sort_by(f32::total_cmp); let usual = gaps.get(gaps.len() * 2 / 5).copied().unwrap_or(0.0).max(0.0); let wide = if usual > 0.08 { usual * 1.5 + 0.08 } else { usual + 0.13 };
    let mut t = String::new(); let mut last: Option<&Letter> = None; let mut held = false; let mut mark = None;
    for (i, l) in ls.iter().enumerate() {
        if blank(&l.t) { held = true; continue }
        if let Some(p) = last { let z = l.size.max(p.size); let near = |a: &Letter, b: &Letter| a.x > b.x - 0.35 * z && a.e < b.e + 0.35 * z && a.x < b.e;
            if let (Some(a), true) = (accent(&l.t), near(l, p) && l.x < p.e - 0.1 * z) { if t.ends_with(|c: char| c.is_alphabetic()) { t.push(a); continue } }
            if held && (l.x - p.e) / z > 0.02 || (l.x - p.e) / z > wide || held && usual <= 0.08 || (l.seq < p.seq || l.seq > p.seq + 8) && l.x > p.e - 0.02 * z { t.push(' ') } }
        held = false;
        if let (Some(a), Some(n)) = (accent(&l.t), ls.get(i + 1)) { if n.t.starts_with(|c: char| c.is_alphabetic()) && l.x >= n.x - 0.3 * n.size && l.e <= n.e + 0.3 * n.size && l.x < n.e - 0.1 * n.size { mark = Some(a); last = Some(l); continue } } // "´" then "e"
        match mark.take() { Some(a) => { let mut cs = l.t.chars(); t.push(cs.next().map_or(' ', |c| if c == 'ı' { 'i' } else { c })); t.push(a); t.extend(cs) } None => t += &l.t } last = Some(l)
    }
    let o = dots(&turned(&plain(&t)));
    Seg { x, e, y, size, bold, row, text: o.split_whitespace().collect::<Vec<_>>().join(" "), apart: ls[0].apart }
}
/// "Chapter 3 . . . . . . . 12": the dots that lead the eye to a page number.
fn dots(t: &str) -> String {
    let mut o = String::with_capacity(t.len()); let mut run = String::new();
    for c in t.chars().chain(['\0']) { if c == '.' || c == '…' || c == ' ' && !run.is_empty() { run.push(c); continue } if run.chars().filter(|c| *c != ' ').count() > 4 { o += " … " } else { o += &run } run.clear(); if c != '\0' { o.push(c) } } o
}
fn rtl(c: char) -> bool { matches!(c, '\u{590}'..='\u{8ff}' | '\u{fb1d}'..='\u{fdff}' | '\u{fe70}'..='\u{feff}') }
/// Hebrew and Arabic are drawn from left to right like the rest: turn them around, but not the numbers in them.
fn turned(t: &str) -> String {
    let (r, l) = t.chars().fold((0, 0), |(r, l), c| (r + rtl(c) as usize, l + (c.is_alphabetic() && !rtl(c)) as usize)); if r <= l { return t.into() }
    let cs: Vec<char> = t.nfkc().collect(); let mut o = vec![]; let mut i = cs.len();
    while i > 0 { let c = cs[i - 1]; if c.is_ascii_alphanumeric() { let e = i; while i > 0 && (cs[i - 1].is_ascii_alphanumeric() || matches!(cs[i - 1], '.' | ',' | ':' | '/' | '-') && i > 1 && cs[i - 2].is_ascii_alphanumeric()) { i -= 1 } o.extend(&cs[i..e]) } else { o.push(match c { '(' => ')', ')' => '(', '[' => ']', ']' => '[', c => c }); i -= 1 } } o.into_iter().collect()
}

/// Two columns of text are read one after the other, whatever stands across both comes in its place. Two columns of a
/// table are not: their rows are what makes sense.
fn columns(segs: Vec<Seg>, deep: usize, out: &mut Vec<Vec<Seg>>) { if !cut(&segs, deep, out) { out.push(segs) } }
fn cut(segs: &[Seg], deep: usize, out: &mut Vec<Vec<Seg>>) -> bool {
    if segs.len() < 6 || deep > 14 { return false }
    let mut z: Vec<f32> = segs.iter().map(|s| s.size).collect(); z.sort_by(f32::total_cmp); let em = z[z.len() / 2]; let (mut xs, mut es): (Vec<f32>, Vec<f32>) = (segs.iter().map(|s| s.x).collect(), segs.iter().map(|s| s.e).collect()); xs.sort_by(f32::total_cmp); es.sort_by(f32::total_cmp);
    let mut best: Option<(f32, f32)> = None;
    for i in 3..xs.len() { // where a second column could start, and the end of what comes before it
        let g = xs[i] - 0.01; if xs[i] - xs[i - 1] < 0.3 * em { continue } let left = es.partition_point(|e| *e <= g); let right = xs.len() - i; if left < 3 || right < 3 { continue } let over = segs.len().saturating_sub(left + right); let hole = xs[i] - es[left - 1];
        if hole < 0.75 * em || over * 5 > segs.len() { continue }
        let score = over as f32 / segs.len() as f32 - 0.02 * (hole / em).min(4.0); if best.map_or(false, |b| b.1 <= score) { continue }
        let side = |f: &dyn Fn(&Seg) -> bool| { let v: Vec<&Seg> = segs.iter().filter(|s| f(s)).collect(); let (a, b) = v.iter().fold((f32::MAX, f32::MIN), |(a, b), s| (a.min(s.x), b.max(s.e))); let mut w: Vec<f32> = v.iter().map(|s| (s.e - s.x) / (b - a).max(1.0)).collect(); w.sort_by(f32::total_cmp); let rows = v.iter().map(|s| s.row).collect::<HashSet<_>>().len(); let letters = v.iter().map(|s| s.text.chars().count()).sum::<usize>(); rows >= 3 && letters >= 16 * rows && w[w.len() / 2] > 0.5 };
        if side(&|s| s.e <= g) && side(&|s| s.x >= g) { best = Some((g, score)) }
    }
    let mut segs = segs.to_vec(); segs.sort_by(|a, b| b.y.total_cmp(&a.y).then(a.x.total_cmp(&b.x)));
    let Some((g, _)) = best else { // a table over two columns: look above and below the widest blank between two lines
        let (mut low, mut at) = (f32::MAX, (0.5 * em, 0)); let mut i = 0; while i < segs.len() { let r = segs[i].row; let j = segs[i..].iter().position(|s| s.row != r).map_or(segs.len(), |k| i + k); let top = segs[i..j].iter().map(|s| s.y + 0.75 * s.size).fold(f32::MIN, f32::max); if i > 0 && low - top > at.0 { at = (low - top, i) } low = segs[i..j].iter().map(|s| s.y - 0.25 * s.size).fold(low, f32::min); i = j }
        if at.1 == 0 { return false } let (a, b) = segs.split_at(at.1); let was = out.len(); let first = cut(a, deep + 1, out); if !first { out.push(a.to_vec()) } let second = cut(b, deep + 1, out); if !second { out.push(b.to_vec()) } if !first && !second { out.truncate(was); return false } return true;
    };
    // bands between what stands across, from the top down
    let (mut l, mut r, mut mid): (Vec<Seg>, Vec<Seg>, Vec<Seg>) = (vec![], vec![], vec![]);
    let flush = |l: &mut Vec<Seg>, r: &mut Vec<Seg>, out: &mut Vec<Vec<Seg>>| { if !l.is_empty() { columns(std::mem::take(l), deep + 1, out) } if !r.is_empty() { columns(std::mem::take(r), deep + 1, out) } };
    for s in segs { let across = s.x < g && s.e > g; if across { flush(&mut l, &mut r, out); mid.push(s) } else { if !mid.is_empty() { if mid.iter().any(|m| m.row == s.row) { mid.push(s); continue } out.push(std::mem::take(&mut mid)) } if s.e <= g { l.push(s) } else { r.push(s) } } }
    if !mid.is_empty() { out.push(mid) } flush(&mut l, &mut r, out); true
}

/// "1.", "a)", "•": the start of an item.
fn item(t: &str) -> bool { let w = t.split(' ').next().unwrap_or(""); let b = w.trim_start_matches('('); matches!(w, "•" | "-" | "–" | "—" | "*" | "◦" | "▪" | "■" | "●" | "○" | "➢" | "✓" | "·" | "") || w.len() <= 6 && b.ends_with(['.', ')']) && { let c = b.trim_end_matches(['.', ')']); !c.is_empty() && (c.chars().all(|c| c.is_ascii_digit() || c == '.') || c.chars().count() == 1 && c.chars().all(|c| c.is_alphabetic()) || c.chars().all(|c| matches!(c, 'i' | 'v' | 'x'))) } }
fn join(a: &mut String, b: &str) {
    if a.ends_with('-') && !a.ends_with(" -") && b.starts_with(|c: char| c.is_lowercase()) && a[..a.len() - 1].ends_with(|c: char| c.is_alphabetic()) { a.pop(); a.push_str(b) } else { a.push(' '); a.push_str(b) }
}
struct Line { x: f32, e: f32, y: f32, size: f32, bold: bool, text: String, cells: usize, /** where each cell starts, on the page and in the text */ at: Vec<(f32, usize)>, /** and where it ends on the page */ ends: Vec<f32> }
fn paragraphs(mut segs: Vec<Seg>) -> Vec<Para> {
    segs.sort_by(|a, b| a.row.cmp(&b.row).then(a.x.total_cmp(&b.x))); let mut ls: Vec<Line> = vec![]; let mut row = usize::MAX;
    // the places where the cells of several rows start
    let mut starts: Vec<f32> = segs.windows(2).filter(|w| w[0].row == w[1].row && w[1].x - w[0].e > 1.25 * w[1].size && !item(&w[0].text)).map(|w| w[1].x).collect(); starts.sort_by(f32::total_cmp); let col = |x: f32| starts.partition_point(|s| *s < x + 1.5) - starts.partition_point(|s| *s < x - 1.5) > 1;
    for s in segs {
        if s.row == row { let l = ls.last_mut().unwrap(); let far = (s.x - l.e > if s.apart { 1.3 } else { 2.2 } * s.size || col(s.x)) && !(item(&l.text) && (!l.text.contains(' ') || !figure(&s.text) || s.text.bytes().all(|c| c.is_ascii_digit()))); l.text.push_str(if far { " | " } else { " " }); if far { l.at.push((s.x, l.text.len())); l.ends.push(s.e) } else if let Some(e) = l.ends.last_mut() { *e = e.max(s.e) } l.cells += far as usize; l.text.push_str(&s.text); l.e = l.e.max(s.e); l.bold &= s.bold; if s.size > l.size { l.size = s.size; l.y = s.y } continue }
        row = s.row; ls.push(Line { x: s.x, e: s.e, y: s.y, size: s.size, bold: s.bold, text: s.text, cells: 1, at: vec![(s.x, 0)], ends: vec![s.e] })
    }
    let mut i = 1; while i < ls.len() { // a line that starts under the second cell of the row above goes on with it
        let (a, b) = ls.split_at_mut(i); let (p, l) = (a.last_mut().unwrap(), &b[0]); let under: Option<Vec<usize>> = if p.cells > 1 && l.x > p.x + 1.5 && p.y - l.y < 1.4 * l.size && (p.size - l.size).abs() < 0.5 { l.at.iter().map(|c| p.at.iter().position(|a| (a.0 - c.0).abs() < 1.5)).collect() } else { None };
        let Some(under) = under else { i += 1; continue }; let ends: Vec<usize> = l.at.iter().skip(1).map(|c| c.1 - 3).chain([l.text.len()]).collect(); let more: Vec<String> = l.at.iter().zip(&ends).map(|(c, e)| l.text[c.1..*e].to_string()).collect();
        for (k, m) in under.iter().zip(&more).rev() { let e = p.at.get(k + 1).map_or(p.text.len(), |a| a.1 - 3); p.text.insert_str(e, &format!(" {m}")); for a in &mut p.at[k + 1..] { a.1 += m.len() + 1 } } for (k, e) in under.iter().zip(&l.ends) { p.ends[*k] = p.ends[*k].max(*e) } p.e = p.e.max(l.e); p.y = l.y; ls.remove(i);
    }
    let mut steps: Vec<f32> = ls.windows(2).filter(|w| (w[0].size - w[1].size).abs() < 0.1 * w[0].size).map(|w| (w[0].y - w[1].y) / w[1].size).filter(|d| *d > 0.6 && *d < 2.6).collect(); steps.sort_by(f32::total_cmp); let step = steps.get(steps.len() * 2 / 5).copied().unwrap_or(1.2);
    // how far to the right the lines go, in each run of lines that look alike
    let alike = |p: &Line, l: &Line| { let d = (p.y - l.y) / l.size.max(p.size); d > 0.0 && d <= step * 1.32 + 0.02 && (p.size - l.size).abs() <= 0.08 * p.size && p.bold == l.bold && (p.cells > 1) == (l.cells > 1) };
    let mut rights = vec![0f32; ls.len()]; let mut i = 0; while i < ls.len() { let mut j = i + 1; while j < ls.len() && alike(&ls[j - 1], &ls[j]) { j += 1 } let mut es: Vec<f32> = ls[i..j].iter().map(|l| l.e).collect(); es.sort_by(f32::total_cmp); let r = es[(es.len() * 9 / 10).min(es.len() - 1)]; rights[i..j].fill(r); i = j }
    let left = ls.iter().map(|l| l.x).fold(f32::MAX, f32::min); let mut out: Vec<Para> = vec![]; let mut tables: Vec<(usize, Vec<usize>)> = vec![];
    for i in 0..ls.len() {
        let l = &ls[i]; let prev = i.checked_sub(1).map(|i| &ls[i]);
        // the end of a long name, between two rows
        let inside = l.cells == 1 && i > 0 && ls[i - 1].cells > 2 && ls.get(i + 1).is_some_and(|n| n.cells > 2 && l.e < n.at[1].0 && l.y - n.y < 2.4 * l.size) && ls[i - 1].y - l.y < 2.4 * l.size && l.e < ls[i - 1].at[1].0;
        let table = inside || l.cells > 1 && (i > 0 && ls[i - 1].cells > 1 || ls.get(i + 1).map_or(false, |n| n.cells > 1) || l.cells > 2);
        let new = match prev { None => true, Some(p) => {
            let word = l.text.split(' ').next().map_or(0, |w| w.chars().count()) as f32 * (l.e - l.x) / l.text.chars().count().max(1) as f32;
            !alike(p, l) || item(&l.text) || rights[i] - p.e > word + 1.6 * l.size || l.x > left + 0.8 * l.size && p.x < l.x - 0.8 * l.size && !item(&p.text) && i > 1 && ls[i - 2].x < l.x - 0.8 * l.size
        } };
        if table { match (out.last(), tables.last_mut()) { (Some(q), Some(t)) if q.table && t.0 == out.len() - 1 => t.1.push(i), _ => tables.push((out.len(), vec![i])) } }
        match out.last_mut() { Some(q) if q.table && table => { q.text.push('\n'); q.text += &l.text } Some(q) if !new && !table && !q.table => join(&mut q.text, &l.text), _ => out.push(Para { text: l.text.clone(), size: l.size, bold: l.bold, table }) }
    }
    for (p, rows) in tables { if let Some(t) = grid(&rows.iter().map(|i| &ls[*i]).collect::<Vec<_>>()) { out[p].text = t } } out
}
/// A number that is not a year: rows of a table have some, the names of its columns do not.
fn figure(t: &str) -> bool { let b = t.trim_start_matches(['$', '€', '£', '<', '>', '~', '+', '-', '−', '–', '(', '.', 'e', 'r', '⁻', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹']); let year = b.len() >= 4 && b.len() < 7 && ["17", "18", "19", "20"].iter().any(|y| b.starts_with(y)) && b.as_bytes()[..4].iter().all(u8::is_ascii_digit) && !b.contains([',', '.']); b.starts_with(|c: char| c.is_ascii_digit()) && !year && !b.contains(|c: char| c.is_alphabetic() && c != 'e') }
/// The rows of a table with every cell under its own column, the empty ones too: without it, a total that has no number for
/// 2023 would be read as the one of 2023. Names written over several lines, or over several columns, are put together.
fn grid(ls: &[&Line]) -> Option<String> {
    let rows: Vec<Vec<(f32, f32, &str)>> = ls.iter().map(|l| (0..l.at.len()).map(|k| (l.at[k].0, l.ends[k], l.text[l.at[k].1..l.at.get(k + 1).map_or(l.text.len(), |a| a.1 - 3)].trim())).collect()).collect(); let many = rows.len(); if many < 2 { return None }
    // the columns: the cells that stand one under the other, the narrow ones first. One that covers several of them is a title
    let mut all: Vec<(f32, f32)> = rows.iter().flatten().map(|c| (c.0, c.1.max(c.0 + 0.5))).collect(); all.sort_by(|a, b| (a.1 - a.0).total_cmp(&(b.1 - b.0))); let mut body: Vec<(f32, f32, usize)> = vec![];
    for (x, e) in all { let on: Vec<usize> = (0..body.len()).filter(|i| { let b = body[*i]; e.min(b.1) - x.max(b.0) > 0.25 * (e - x).min(b.1 - b.0) }).collect(); match on[..] { [] => body.push((x, e, 1)), [i] => { let o = body.iter().enumerate().filter(|(j, _)| *j != i).fold((f32::MIN, f32::MAX), |a, (_, b)| if b.0 > body[i].0 { (a.0, a.1.min(b.0)) } else { (a.0.max(b.1), a.1) }); let b = &mut body[i]; *b = (b.0.min(x.max(o.0)), b.1.max(e.min(o.1)), b.2 + 1) } _ => {} } }
    if many > 5 { body.retain(|b| b.2 * 12 > many || b.2 > 3) } body.sort_by(|a, b| a.0.total_cmp(&b.0)); let wide = body.len(); if !(2..=60).contains(&wide) { return None }
    let marks: Vec<f32> = body.windows(2).map(|w| (w[0].1 + w[1].0) / 2.0).collect(); let from = |c: usize| if c == 0 { f32::MIN } else { marks[c - 1] }; let to = |c: usize| marks.get(c).copied().unwrap_or(f32::MAX);
    // the columns a cell stands over
    let over = |x: f32, e: f32| -> Vec<usize> { let v: Vec<usize> = (0..wide).filter(|c| { let (a, b, _) = body[*c]; let o = e.min(b) - x.max(a); o > 0.5 * (b - a) }).collect(); if v.len() > 1 { return v } let m = (x + e) / 2.0; vec![(0..wide).find(|c| m >= from(*c) && m < to(*c)).unwrap_or(wide - 1)] };
    let place = |r: &[(f32, f32, &str)], head: bool| -> Vec<String> { let mut o = vec![String::new(); wide]; for (x, e, t) in r { let cs = over(*x, *e); // numbers that nearly touch were taken for one cell
            let ws: Vec<&str> = t.split(' ').collect(); if cs.len() > 1 && ws.len() == cs.len() && ws.iter().all(|w| w.starts_with(|c: char| c.is_ascii_digit()) || figure(w) || matches!(*w, "W" | "NA" | "—" | "--")) { for (c, w) in cs.iter().zip(ws) { o[*c] += w } continue }
            for c in if head { &cs[..] } else { &cs[..1] } { if !o[*c].is_empty() { o[*c].push(' ') } o[*c] += t } } o };
    // the names of the columns: the rows before the first number
    let mut top = 0; while top < many && top < 7 && !rows[top].iter().any(|c| figure(c.2)) && (top == 0 || { let f = place(&rows[top], true); let named = rows[..top].iter().any(|r| !place(r, true)[0].is_empty()); f[0].is_empty() || f[0].starts_with(|c: char| c.is_lowercase()) || !named && rows.iter().flatten().any(|c| figure(c.2)) && f[1..].iter().any(|c| c.chars().count() > 2) }) { top += 1 } if top == many { top = 1 }
    let mut out: Vec<Vec<String>> = vec![]; if top > 0 { let mut h = vec![String::new(); wide]; for r in &rows[..top] { for (a, b) in h.iter_mut().zip(place(r, true)) { if !b.is_empty() { if !a.is_empty() { a.push(' ') } *a += &b } } } out.push(h) }
    for r in &rows[top..] { let c = place(r, false); // a row that goes on over two lines
        if let Some(p) = out.last_mut().filter(|_| r.len() == 1 && c[0].starts_with(|c: char| c.is_lowercase())) { p[0].push(' '); p[0] += &c[0]; continue }
        if let Some(p) = out.last_mut().filter(|_| top > 0) { let had = p.iter().filter(|c| figure(c)).count(); if c[0].is_empty() && !p[0].is_empty() && had <= figure(&p[0]) as usize && c.iter().any(|c| figure(c)) && c.iter().enumerate().all(|(i, x)| !figure(x) || p[i].is_empty()) { for (a, b) in p.iter_mut().zip(c) { if !b.is_empty() { if !a.is_empty() { a.push(' ') } *a += &b } } continue } }
        out.push(c) }
    Some(out.iter().map(|r| r.join(" | ")).collect::<Vec<_>>().join("\n"))
}
