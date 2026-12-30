//! Pages that are pictures: the words found on them are put back as if they had been typed, and the rest of the reader
//! does not see the difference.
use crate::page::Letter;
use pythia_scan::{page, Reader, Word};
pub use pythia_scan::get::{get, SIZE};
use std::path::Path;

/// Who reads pictures, and what is told at each page: how many are done, and of how many. `false` stops there.
pub struct Eyes { pub reader: Reader, pub step: Box<dyn Fn(usize, usize) -> bool + Send + Sync> }
pub struct Pages(page::Pages);
impl Eyes {
    /// With the reader of this folder, when it is there.
    pub fn open(dir: &Path, step: Box<dyn Fn(usize, usize) -> bool + Send + Sync>) -> Option<Result<Eyes, String>> { Reader::here(dir).then(|| Reader::open(dir).map(|reader| Eyes { reader, step })) }
    pub fn pages(&self, pdf: &[u8]) -> Result<Pages, String> { page::Pages::open(pdf.to_vec()).map(Pages) }
    /// The page `n`, from 0.
    pub fn page(&self, p: &Pages, n: usize) -> Result<Vec<Letter>, String> { let Some((pic, k)) = p.0.draw(n) else { return Ok(vec![]) }; Ok(letters(self.reader.read(&pic)?, Some(k))) }
    pub fn picture(&self, v: &[u8]) -> Result<Vec<Letter>, String> { Ok(letters(self.reader.read(&page::picture(v)?)?, None)) }
}
/// `k` points of the picture make one of the page. A photo has no size of its own: its text is taken to be of a usual one.
fn letters(mut ws: Vec<Word>, k: Option<f32>) -> Vec<Letter> {
    if ws.is_empty() { return vec![] }
    // the lines, and the size that most of the text has: a box around "yes" is not as high as one around "gypsum"
    let lines = groups(&ws);
    let mut sizes: Vec<(f32, usize)> = lines.iter().map(|l| (ws[l.0].size, ws[l.0..l.1].iter().map(|w| w.text.len()).sum())).collect(); sizes.sort_by(|a, b| a.0.total_cmp(&b.0)); let half = sizes.iter().map(|x| x.1).sum::<usize>() / 2; let mut n = 0; let usual = sizes.iter().find(|x| { n += x.1; n >= half }).map_or(sizes[0].0, |x| x.0);
    // dots that fill an empty cell, and dust
    let alone: Vec<bool> = { let mut n: std::collections::HashMap<u32, usize> = Default::default(); for w in &ws { *n.entry(w.line).or_default() += 1 } ws.iter().map(|w| n[&w.line] == 1).collect() }; let lost: Vec<bool> = (0..ws.len()).map(|i| ws[i].text.chars().all(|c| matches!(c, '.' | '·' | '•' | ':')) && i > 0 && i + 1 < ws.len() && ws[i].x - ws[i - 1].e > 0.25 * usual && ws[i + 1].x - ws[i].e > 0.25 * usual).collect(); let mut i = 0; ws.retain(|w| { i += 1; if lost[i - 1] { return false } if alone[i - 1] && w.text.chars().all(|c| matches!(c, '.' | ',' | ':' | ';' | '\'' | '`' | '·' | '•' | '_' | '|' | '…')) { return false } let r = w.size / usual; let sign = w.text.chars().any(char::is_alphanumeric); r > 0.75 || sign && (r > 0.6 || w.text.chars().any(|c| c.is_ascii_digit())) || w.text.chars().count() > 3 }); if ws.is_empty() { return vec![] }
    let lines = groups(&ws);
    for w in &mut ws { let r = w.size / usual; w.size = if (0.72..1.38).contains(&r) { usual } else { usual * 1.3f32.powf((r.ln() / 1.3f32.ln()).round()) } }
    // a small number over a line belongs to the word before it
    for i in 0..lines.len() { let (a, b) = lines[i]; if b - a > 1 || ws[a].text.len() > 2 || !ws[a].text.chars().all(|c| c.is_ascii_digit() || matches!(c, '*' | '†')) { continue } let s = ws[a].clone(); if let Some(l) = lines.iter().map(|l| (&ws[l.0], &ws[l.1 - 1])).find(|(f, z)| f.line != s.line && f.x < s.x && z.e + 2.0 * f.size > s.e && f.y - s.y > 0.15 * f.size && f.y - s.y < 1.35 * f.size).map(|l| (l.0.y, l.0.size)) { ws[a].y = l.0; ws[a].size = l.1 } }
    let k = k.unwrap_or(usual / 10.0); let foot = ws.iter().map(|w| w.y).fold(0.0, f32::max) + 10.0 * k; let mut out: Vec<Letter> = vec![];
    // a line is one piece, unless there are holes between its numbers: then they are cells that nearly touch
    let cell = |t: &str| t.chars().any(|c| c.is_ascii_digit()) && t.chars().filter(|c| c.is_alphabetic()).count() < 2 || matches!(t, "W" | "w" | "NA" | "N/A" | "—" | "–" | "--" | "-" | "XX"); let mut i = 0;
    let space = { let mut v: Vec<f32> = ws.windows(2).filter(|w| w[0].line == w[1].line).map(|w| (w[1].x - w[0].e) / w[0].size).collect(); v.sort_by(f32::total_cmp); v.get(v.len() / 4).copied().unwrap_or(0.3).clamp(0.2, 1.0) };
    while i < ws.len() { let mut j = i + 1; while j < ws.len() && ws[j].line == ws[i].line && !{ let (a, b) = (&ws[j - 1], &ws[j]); let hole = (b.x - a.e) / a.size; hole > 2.0 + space || hole > (space * 2.2).max(0.6) && cell(&a.text) && cell(&b.text) } { j += 1 }
        let w = &ws[i]; let mut text = ws[i..j].iter().map(|w| &w.text[..]).collect::<Vec<_>>().join(" ");
        // a number on its own whose digits are not sure says so, all the way to the answer
        if j == i + 1 && w.digit < 0.9 && w.text.bytes().filter(u8::is_ascii_digit).count() > 1 && w.text.bytes().all(|c| c.is_ascii_digit() || matches!(c, b'.' | b',' | b'-' | b'$')) { text.push('?') }
        let seq = out.len() as u32; out.push(Letter { t: text.into(), x: w.x / k, y: (foot - w.y) / k, e: ws[j - 1].e.max(w.x + 1.0) / k, size: w.size / k, turn: 0, bold: false, seq, apart: true }); i = j }
    out
}
/// From where to where the words of one line go.
fn groups(ws: &[Word]) -> Vec<(usize, usize)> { let mut o: Vec<(usize, usize)> = vec![]; for (i, w) in ws.iter().enumerate() { match o.last_mut() { Some(l) if ws[l.0].line == w.line => l.1 = i + 1, _ => o.push((i, i + 1)) } } o }
