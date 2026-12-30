//! Opens a document and gives its text: pages, titles, paragraphs. Then finds the passages that answer a question,
//! and lays them before a small language model. Nothing here is a model, and nothing here touches the network.
// the short lines this repository is written in
#![allow(clippy::possible_missing_else, clippy::unnecessary_map_or, clippy::needless_range_loop, clippy::type_complexity, clippy::precedence, clippy::manual_is_multiple_of)]
pub mod asked;
mod crypt;
pub mod find;
pub mod give;
mod flow;
mod font;
mod office;
mod page;
mod pdf;
pub mod reckon;
#[cfg(feature = "scan")] pub mod scan;
/// Built without the part that reads pictures: nobody can.
#[cfg(not(feature = "scan"))] pub mod scan { pub enum Eyes {} }
pub mod shelf;
pub mod skill;
mod tags;
mod text;
mod zip;

use serde::{Deserialize, Serialize};
use std::{cell::Cell, collections::HashMap, path::Path, time::{Duration, Instant}};

/// The largest file, how long one may take, how much it may unpack, how many pages and letters are kept.
const HEAVY: usize = 300 << 20;
const SECS: u64 = 25;
const UNPACKED: usize = 600 << 20;
const PAGES: usize = 5000;
const LETTERS: usize = 20 << 20;

/// How long a file may take, and how much it may unpack: a small file can hold a very large one.
pub struct Clock { end: Instant, spent: Cell<usize>, most: usize }
impl Clock {
    pub fn new(secs: u64, most: usize) -> Clock { Clock { end: Instant::now() + Duration::from_secs(secs), spent: Cell::new(0), most } }
    pub fn over(&self) -> bool { self.spent.get() >= self.most || Instant::now() > self.end }
    pub fn spend(&self, n: usize) { self.spent.set(self.spent.get().saturating_add(n)) }
    /// The largest thing that may be unpacked now.
    pub fn room(&self) -> usize { (self.most - self.spent.get().min(self.most)).min(48 << 20) }
}

/// What the parts of a document are called.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)] #[serde(rename_all = "lowercase")] pub enum Unit { Page, Slide, Sheet, /** it has none: a note, a page of the web */ None }
/// A paragraph, a title (`head` from 1 to 6), or a table with a row on each line, the first one naming the columns.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)] pub struct Block { #[serde(default, skip_serializing_if = "zero")] pub head: u8, #[serde(default, skip_serializing_if = "not")] pub table: bool, pub text: String }
fn zero(n: &u8) -> bool { *n == 0 }
fn not(b: &bool) -> bool { !b }
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)] pub struct Page { /** the name of a sheet */ #[serde(default, skip_serializing_if = "String::is_empty")] pub name: String, /** it was a picture, and its words were read on it */ #[serde(default, skip_serializing_if = "not")] pub scan: bool, pub blocks: Vec<Block> }
#[derive(Clone, Debug, Serialize, Deserialize)] pub struct Doc { pub name: String, pub unit: Unit, pub pages: Vec<Page>, /** what could not be read in it, in words for people */ #[serde(default, skip_serializing_if = "String::is_empty")] pub note: String }
impl Doc {
    pub fn words(&self) -> usize { self.pages.iter().flat_map(|p| &p.blocks).map(|b| b.text.split_whitespace().count()).sum() }
    /// "12 pages", "3 slides", "400 rows", "about 800 words".
    pub fn size(&self) -> String { let n = self.pages.len(); let w = match self.unit { Unit::Page => "page", Unit::Slide => "slide", Unit::Sheet => "sheet", Unit::None => { if let [p] = &self.pages[..] { if let [t] = &p.blocks[..] { if t.table { let r = t.text.lines().count().saturating_sub(1); return format!("{} row{}", group(r), if r == 1 { "" } else { "s" }) } } } let w = self.words(); return if w < 100 { format!("{w} word{}", if w == 1 { "" } else { "s" }) } else { let k = if w < 1000 { 10 } else if w < 10_000 { 100 } else { 1000 }; format!("about {} words", group((w + k / 2) / k * k)) } } }; format!("{} {w}{}", group(n), if n == 1 { "" } else { "s" }) }
}
fn group(n: usize) -> String { let s = n.to_string(); let mut o = String::new(); for (i, c) in s.chars().enumerate() { if i > 0 && (s.len() - i) % 3 == 0 { o.push(',') } o.push(c) } o }

/// What the readers write into: paragraphs, one after the other, on pages.
pub struct Builder { pages: Vec<Page>, cur: String, rows: Option<Vec<String>>, pub unit: Unit, letters: usize }
impl Builder {
    fn new() -> Builder { Builder { pages: vec![Page::default()], cur: String::new(), rows: None, unit: Unit::None, letters: 0 } }
    pub fn push(&mut self, s: &str) { if self.letters < LETTERS { self.letters += s.len(); self.cur += s } }
    /// Text where a line break is only a space.
    pub fn words(&mut self, s: &str) { let gap = s.starts_with(char::is_whitespace); for (i, w) in s.split_whitespace().enumerate() { if (i > 0 || gap) && !self.cur.is_empty() && !self.cur.ends_with(char::is_whitespace) { self.cur.push(' ') } self.push(w) } if s.ends_with(char::is_whitespace) && !self.cur.is_empty() && !self.cur.ends_with(char::is_whitespace) { self.cur.push(' ') } }
    pub fn current(&self) -> &str { &self.cur }
    pub fn is_empty(&self) -> bool { self.cur.trim().is_empty() }
    pub fn full(&self) -> bool { self.letters >= LETTERS }
    pub fn pages(&self) -> usize { self.pages.len() }
    fn take(&mut self) -> String { let t = flow::plain(&std::mem::take(&mut self.cur)); let mut o = String::with_capacity(t.len()); for (i, l) in t.trim_matches('\n').trim_end().split('\n').enumerate() { if i > 0 { o.push('\n') } let ind = l.len() - l.trim_start().len(); if ind < l.len() { o += &l[..ind]; let mut gap = false; for c in l[ind..].trim_end().chars() { if c == ' ' { gap = true } else { if gap { o.push(' ') } gap = false; o.push(c) } } } } o }
    /// The next row of a table.
    pub fn row(&mut self) { if self.rows.is_some() { let r = self.take(); if !r.trim().is_empty() { self.rows.as_mut().unwrap().push(r.trim().replace('\n', " ")) } } else { self.end(0); self.rows = Some(vec![]) } }
    /// The paragraph is over, or the table. `head` says how high a title it is.
    pub fn end(&mut self, head: u8) {
        if self.rows.is_some() { self.row(); let r = self.rows.take().unwrap(); if !r.is_empty() { self.pages.last_mut().unwrap().blocks.push(Block { head: 0, table: r.len() > 1, text: r.join("\n") }) } return }
        let t = self.take(); if t.trim().is_empty() || t.trim() == "•" { return } let head = if t.chars().count() > 250 { 0 } else { head }; self.pages.last_mut().unwrap().blocks.push(Block { head, table: false, text: if head > 0 { t.split_whitespace().collect::<Vec<_>>().join(" ") } else { t } })
    }
    pub fn turn(&mut self) { if self.pages.len() < PAGES { self.pages.push(Page::default()) } }
    /// A new part with a name, in place of the empty one a document starts with.
    pub fn turn_to(&mut self, name: Option<&str>) { if self.pages.len() > 1 || !self.pages[0].blocks.is_empty() || !self.pages[0].name.is_empty() { self.turn() } else if name.is_none() { self.pages[0].name = " ".into() } if let Some(n) = name { self.pages.last_mut().unwrap().name = n.into() } }
}

/// A line that stands as a title: a numbered one, "Article 5", or a few words in capitals.
pub(crate) fn titled(t: &str, bold: bool) -> bool {
    let n = t.chars().count(); if !(3..=110).contains(&n) || t.contains('\n') || t.ends_with(['.', ',', ';', ':']) && !t.ends_with("..") && !bold || t.contains(" | ") || t.contains(" … ") { return false } let l = t.chars().filter(|c| c.is_alphabetic()).count(); if l < 3 || l * 2 < n { return false }
    let first = t.split(' ').next().unwrap_or("").to_lowercase(); let rest = t[t.find(' ').unwrap_or(t.len())..].trim_start(); let numbered = first.trim_end_matches('.').split('.').all(|x| !x.is_empty() && x.len() < 4 && x.bytes().all(|c| c.is_ascii_digit())) && first.len() < 9;
    let named = ["article", "section", "chapter", "chapitre", "annexe", "annex", "appendix", "part", "partie", "title", "titre", "clause", "kapitel", "abschnitt", "artikel", "anhang", "capítulo", "artículo", "sección", "anexo", "schedule", "exhibit"].contains(&&*first) && rest.starts_with(|c: char| c.is_ascii_digit() || c.is_uppercase());
    let caps = !t.chars().any(|c| c.is_lowercase()) && l >= 4; bold && n <= 90 || (numbered && rest.starts_with(|c: char| c.is_uppercase()) && n <= 80 && (first.contains('.') || caps)) || named && n <= 90 || caps && n <= 80
}

// ---------- the files people have ----------
pub const EXTENSIONS: [&str; 24] = ["pdf", "docx", "odt", "pptx", "odp", "xlsx", "ods", "epub", "rtf", "html", "htm", "md", "txt", "csv", "tsv", "json", "xml", "yaml", "log", "tex", "py", "js", "rs", "c"];
/// How the answer begins when a file can only be read by somebody with eyes.
pub const SCAN: &str = "This one is a scan";
const PICTURES: &str = "This one is a scan: its pages are pictures.";
const PICTURE: &str = "This one is a scan, or a picture.";
const BROKEN: &str = "This file is damaged, or it is not what its name says. Pythia could not open it.";

/// Open a file of this computer.
pub fn open(p: &Path) -> Result<Doc, String> { open_with(p, None) }
/// The same with somebody who reads pictures.
pub fn open_with(p: &Path, eyes: Option<&scan::Eyes>) -> Result<Doc, String> {
    let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(); let m = std::fs::metadata(p).map_err(|_| format!("{name} is not there anymore."))?; if m.is_dir() { return Err("That is a folder. Drop the files in it, a few at a time.".into()) }
    if m.len() as usize > HEAVY { return Err(format!("{name} is {} MB. Pythia reads documents up to {} MB.", m.len() >> 20, HEAVY >> 20)) } read_with(&name, std::fs::read(p).map_err(|e| format!("{name} could not be opened: {e}"))?, eyes)
}
/// The same from its bytes. It runs apart: whatever is wrong in a file only costs that file.
pub fn read(name: &str, b: Vec<u8>) -> Result<Doc, String> { read_with(name, b, None) }
pub fn read_with(name: &str, b: Vec<u8>, eyes: Option<&scan::Eyes>) -> Result<Doc, String> {
    std::thread::scope(|s| std::thread::Builder::new().name("reader".into()).stack_size(64 << 20).spawn_scoped(s, || parse(name, &b, eyes)).map_err(|e| e.to_string())?.join().unwrap_or_else(|_| Err(BROKEN.into())))
}
fn parse(name: &str, v: &[u8], eyes: Option<&scan::Eyes>) -> Result<Doc, String> {
    let clock = Clock::new(SECS, UNPACKED); let ext = name.rsplit_once('.').map_or(String::new(), |x| x.1.to_lowercase()); let mut b = Builder::new(); let is = |m: &[u8]| v.starts_with(m); let mut note = String::new(); let mut seen: Vec<usize> = vec![];
    if v.iter().all(|c| c.is_ascii_whitespace()) { return Err("This file is empty.".into()) }
    if v[..v.len().min(1024)].windows(5).any(|w| w == b"%PDF-") { note = pdf_doc(v, &clock, &mut b, eyes, &mut seen)? }
    else if is(b"PK\x03\x04") || is(b"PK\x05\x06") {
        let z = zip::Zip::open(v, &clock).ok_or(BROKEN)?; if z.locked { return Err(LOCKED.into()) } let kind = z.text("mimetype").unwrap_or_default();
        if z.has("word/document.xml") { office::docx(&z, &mut b) } else if z.has("ppt/presentation.xml") { office::pptx(&z, &mut b) } else if z.has("xl/workbook.xml") { office::xlsx(&z, &mut b) } else if kind.contains("epub") || z.has("META-INF/container.xml") { office::epub(&z, &mut b) }
        else if kind.contains("opendocument") { if z.text("META-INF/manifest.xml").map_or(false, |m| m.contains("encryption-data")) { return Err(LOCKED.into()) } office::open_document(&z, &mut b, if kind.contains("spreadsheet") { Unit::Sheet } else if kind.contains("presentation") { Unit::Slide } else { Unit::Page }) }
        else { return Err(if z.has("Index/Document.iwa") || ["pages", "numbers", "key"].contains(&&*ext) { "This one is from Apple's own programs. Export it as a PDF, then drop it here.".into() } else { "This is an archive. Open it, and drop the documents that are in it.".into() }) }
        if clock.over() { note = "It is very large: only its beginning was read.".into() }
    } else if is(b"{\\rtf") { text::rtf(v, &mut b) }
    else if is(&[0xd0, 0xcf, 0x11, 0xe0]) { let new = match &*ext { "xls" => "xlsx", "ppt" | "pps" => "pptx", _ => "docx" }; return Err(if ["docx", "xlsx", "pptx"].contains(&&*ext) { LOCKED.into() } else { format!("This is the old Office format. Save it as .{new} or as a PDF, then drop it here.") }) }
    else if is(b"\x89PNG") || is(b"\xff\xd8\xff") || is(b"GIF8") || is(b"BM") && ext == "bmp" || is(b"RIFF") && v.get(8..12) == Some(b"WEBP") || is(b"II*\0") || is(b"MM\0*") || v.get(4..8) == Some(b"ftyp") && ["heic", "heif", "avif"].contains(&&*ext) { pictured(v, &mut b, eyes)?; seen.push(0) }
    else if !text::is_text(v) { return Err(if ext.is_empty() { "Pythia does not know this kind of file.".into() } else { format!("Pythia does not read .{ext} files. It reads PDF, Word, Excel, PowerPoint, LibreOffice, books in .epub, pages of the web, and text of any kind.") }) }
    else { let s = text::decode(v); let near = s.trim_start().chars().take(200).collect::<String>().to_lowercase(); match &*ext { "html" | "htm" | "xhtml" => tags::html(&s, &mut b), "csv" => text::table(&s, false, &mut b), "tsv" => text::table(&s, true, &mut b), "md" | "markdown" | "mdx" => text::notes(&s, true, &mut b), "txt" | "text" | "" if !near.starts_with("<!doctype html") => text::notes(&s, false, &mut b), _ if near.starts_with("<!doctype html") || near.starts_with("<html") => tags::html(&s, &mut b), _ => text::code(&s, &mut b) } }
    if b.full() { note = "It is very large: only its beginning was read.".into() } b.end(0); let mut d = Doc { name: name.into(), unit: b.unit, pages: b.pages, note }; for p in &mut d.pages { p.name = p.name.trim().into() } for i in &seen { if let Some(p) = d.pages.get_mut(*i) { p.scan = true } }
    if d.unit == Unit::None { let all = d.pages.drain(..).flat_map(|p| p.blocks).collect(); d.pages = vec![Page { name: String::new(), scan: !seen.is_empty(), blocks: all }] } while d.pages.len() > 1 && d.pages.last().unwrap().blocks.is_empty() && d.unit != Unit::Page { d.pages.pop(); }
    if d.words() == 0 { return Err(if seen.is_empty() { "There is no text in this file." } else { "No words were found on this picture." }.into()) } Ok(d)
}
const LOCKED: &str = "This one is locked with a password. Open it, save a copy without the password, and drop the copy here.";

#[cfg(feature = "scan")] fn pictured(v: &[u8], b: &mut Builder, eyes: Option<&scan::Eyes>) -> Result<(), String> { let e = eyes.ok_or(PICTURE)?; (e.step)(0, 1); for q in flow::read(e.picture(v)?) { if q.table { b.row(); for l in q.text.lines() { b.push(l); b.row() } b.end(0) } else { b.push(&q.text); b.end(0) } } (e.step)(1, 1); Ok(()) }
#[cfg(not(feature = "scan"))] fn pictured(_: &[u8], _: &mut Builder, _: Option<&scan::Eyes>) -> Result<(), String> { Err(PICTURE.into()) }
/// The pages that are pictures are read by `eyes`, one after the other. What is left in `blind` was not.
#[cfg(feature = "scan")] fn look(eyes: &scan::Eyes, v: &[u8], blind: &mut Vec<usize>, pages: &mut [Vec<flow::Para>], seen: &mut usize) -> Result<Vec<usize>, String> {
    let p = eyes.pages(v)?; let all = blind.len(); let mut done = vec![]; for (i, n) in blind.iter().enumerate() { if !(eyes.step)(i, all) { break } let ps = flow::read(eyes.page(&p, n - 1)?); *seen += ps.iter().map(|p| p.text.chars().filter(|c| !c.is_whitespace()).count()).sum::<usize>(); pages[n - 1] = ps; done.push(n - 1) } blind.drain(..done.len()); if blind.is_empty() { (eyes.step)(all, all); } Ok(done)
}
#[cfg(not(feature = "scan"))] fn look(eyes: &scan::Eyes, _: &[u8], _: &mut Vec<usize>, _: &mut [Vec<flow::Para>], _: &mut usize) -> Result<Vec<usize>, String> { match *eyes {} }

/// The text of a .pdf, with its titles found by their size and what comes back on every page left out.
fn pdf_doc(v: &[u8], clock: &Clock, b: &mut Builder, eyes: Option<&scan::Eyes>, scans: &mut Vec<usize>) -> Result<String, String> {
    let f = pdf::File::open(v, clock).map_err(|e| match e { pdf::Shut::Locked => LOCKED, _ => BROKEN })?; let fonts = page::Fonts::default(); let list = f.pages(PAGES); let all = list.len(); let mut pages: Vec<Vec<flow::Para>> = vec![]; let mut blind: Vec<usize> = vec![]; let (mut kept, mut lost, mut seen) = (0, 0, 0);
    for (i, p) in list.iter().enumerate() { let d = page::draw(&f, &fonts, p); for l in &d.letters { for c in l.t.chars() { if c == font::LOST { lost += 1 } else if !c.is_whitespace() { seen += 1 } } } let ps = flow::read(d.letters); if ps.is_empty() && d.pictures > 0 { blind.push(i + 1) } kept += ps.iter().map(|p| p.text.len()).sum::<usize>(); pages.push(ps); if clock.over() || kept > LETTERS { break } }
    if let (Some(e), false) = (eyes, blind.is_empty()) { *scans = look(e, v, &mut blind, &mut pages, &mut seen)?; kept = pages.iter().flatten().map(|p| p.text.len()).sum() }
    if blind.len() * 10 >= pages.len() * 9 && !blind.is_empty() && seen < 200 || seen < 20 && !blind.is_empty() { return Err(PICTURES.into()) } if lost > seen { return Err("The letters of this file are drawn in a way that cannot be turned back into text.".into()) }
    // the size most letters have is the one of the text
    let mut sizes: HashMap<i32, usize> = HashMap::new(); let mut bold = 0; for p in pages.iter().flatten() { *sizes.entry((p.size * 4.0).round() as i32).or_default() += p.text.len(); bold += if p.bold { p.text.len() } else { 0 } } let body = sizes.iter().max_by_key(|x| (*x.1, *x.0)).map_or(10.0, |x| *x.0 as f32 / 4.0); let heavy = bold * 2 > kept;
    // the same line at the top or at the foot of many pages, whatever number is in it
    let key = |t: &str| -> String { let mut o = String::new(); for c in t.chars() { if c.is_ascii_digit() { if !o.ends_with('#') { o.push('#') } } else if !c.is_whitespace() { o.extend(c.to_lowercase()) } } o }; let edge = |i: usize, n: usize| i < 4 || i + 4 >= n; let folio = |k: &str| k.len() > 1 && k.matches('#').count() == 1 && (k.starts_with('#') || k.ends_with('#')) && !k.contains(['.', ':']); let mut times: HashMap<String, usize> = HashMap::new();
    for p in &pages { let mut k: Vec<String> = p.iter().enumerate().filter(|(i, q)| edge(*i, p.len()) && q.text.len() < 200).map(|(_, q)| key(&q.text)).collect(); k.sort(); k.dedup(); for k in k { *times.entry(k).or_default() += 1 } } let many = 3.max(pages.len() * 3 / 10);
    for (i, p) in pages.iter().enumerate() { if i > 0 { b.turn() } let n = p.len(); for (j, q) in p.iter().enumerate() {
        let k = key(&q.text); if edge(j, n) && n > 1 && (times.get(&k).map_or(false, |t| *t >= many || *t > 2 && folio(&k) && pages.len() > 9) || k.trim_matches(['-', '–', '|', '.', '/']) == "#" || ["#/#", "page#", "page#of#", "page#sur#", "seite#", "seite#von#", "página#", "p.#", "#of#"].contains(&&*k)) { continue }
        let r = q.size / body; let t = &q.text; if !t.chars().any(char::is_alphanumeric) { continue } let short = t.chars().count() < 160 && !q.table && t.chars().filter(|c| c.is_alphabetic()).count() > 2; let h = if short && scans.contains(&i) && t.ends_with(['.', ',', ';']) { 0 } else if short && r >= 1.6 { 1 } else if short && r >= 1.28 { 2 } else if short && r >= 1.09 && !t.ends_with('.') { 3 } else if short && r > 0.9 && titled(t, q.bold && !heavy) { 4 } else { 0 };
        if q.table { b.row(); for l in t.lines() { b.push(l); b.row() } b.end(0) } else { b.push(t); b.end(h) } if b.full() { break }
    } }
    b.unit = Unit::Page; let list = |v: &[usize]| { let mut o: Vec<String> = vec![]; let mut i = 0; while i < v.len() { let s = i; while i + 1 < v.len() && v[i + 1] == v[i] + 1 { i += 1 } o.push(if i > s { format!("{} to {}", v[s], v[i]) } else { v[s].to_string() }); i += 1 } if o.len() > 6 { return format!("{} pages are", v.len()) } let l = o.pop().unwrap(); let many = v.len() > 1; format!("{} {} {}", if many { "Pages" } else { "Page" }, if o.is_empty() { l } else { format!("{} and {l}", o.join(", ")) }, if many { "are" } else { "is" }) };
    Ok(if pages.len() < all { format!("It is very large: only its first {} pages were read.", pages.len()) } else if !blind.is_empty() { let one = blind.len() == 1; format!("{} {}.", list(&blind), if one { "a scan, and was not read" } else { "scans, and were not read" }) } else { String::new() })
}
#[cfg(test)] pub(crate) fn hex(b: &[u8]) -> String { b.iter().map(|b| format!("{b:02x}")).collect() }
