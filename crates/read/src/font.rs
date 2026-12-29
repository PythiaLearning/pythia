//! From the codes a .pdf writes to the letters they stand for. A font says it in up to four places, seldom in all of
//! them: a table made for copying text, the names of its glyphs, the list inside the font, or nothing but habit.
use crate::pdf::{Dict, File, Lex, Obj};
use std::{collections::HashMap, rc::Rc, sync::OnceLock};
use unicode_normalization::UnicodeNormalization;

/// Letters a font could not explain.
pub const LOST: char = '\u{FFFD}';
pub struct Font { /** codes of two bytes */ pub wide: bool, one: Vec<Rc<str>>, map: Map, ucs2: bool, back: HashMap<u32, char>, gids: Option<Vec<u8>>, w: Vec<f32>, ws: HashMap<u32, f32>, dw: f32, pub bold: bool, /** what one unit of a width is worth */ unit: f32, /** from the number of a glyph to its letter, when the numbers follow the alphabet */ shift: u32, /** written from top to bottom */ pub down: bool }

// ---------- names ----------
fn names() -> &'static HashMap<&'static str, &'static str> {
    static N: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    N.get_or_init(|| { let mut w = include_str!("glyphs.txt").split_ascii_whitespace(); let mut m = HashMap::new(); while let (Some(a), Some(b)) = (w.next(), w.next()) { m.insert(a, b); } m })
}
/// The four old tables, from code 32 on: Standard, Mac, Windows, Symbol.
fn codes(i: usize) -> &'static [char] { static C: OnceLock<Vec<Vec<char>>> = OnceLock::new(); &C.get_or_init(|| include_str!("codes.txt").lines().map(|l| l.chars().collect()).collect())[i] }
fn coded(table: usize, c: u8) -> Option<char> { codes(table).get((c as usize).checked_sub(32)?).copied().filter(|c| *c != LOST) }
/// "eacute", "f_i", "uni20AC", "one.oldstyle": what the name of a glyph says.
pub fn glyph(n: &str) -> Option<String> {
    let n = n.split('.').next().unwrap_or(""); if n.is_empty() { return None }
    if n.len() > 2 && n.contains('_') { return n.split('_').map(glyph).collect() }
    let mut cs = n.chars(); let first = cs.next()?; if cs.next().is_none() { return Some(n.into()) } if n == "space" || n == "nbspace" { return Some(" ".into()) }
    if let Some(s) = names().get(n) { return Some((*s).into()) }
    let hex = |h: &str| (h.len() >= 4 && h.len() <= 6 && h.is_ascii()).then(|| u32::from_str_radix(h, 16).ok().and_then(char::from_u32)).flatten();
    if let Some(h) = n.strip_prefix("uni").filter(|h| h.len() >= 4 && h.is_ascii()) { let s: Option<String> = h.as_bytes().chunks(4).map(|c| hex(std::str::from_utf8(c).ok()?)).collect(); if s.is_some() { return s } }
    if let Some(c) = n.strip_prefix('u').and_then(hex) { return Some(c.into()) }
    if let Some(k) = n.strip_prefix("afii100").and_then(|x| x.parse::<u32>().ok()) { if let Some(c) = match k { 17..=22 => char::from_u32(0x410 + k - 17), 23 => Some('Ё'), 24..=49 => char::from_u32(0x416 + k - 24), 65..=70 => char::from_u32(0x430 + k - 65), 71 => Some('ё'), 72..=97 => char::from_u32(0x436 + k - 72), _ => None } { return Some(c.into()) } }
    // a letter and its accents
    const ON: [(&str, char); 14] = [("hungarumlaut", '\u{30b}'), ("commaaccent", '\u{326}'), ("circumflex", '\u{302}'), ("dotaccent", '\u{307}'), ("dieresis", '\u{308}'), ("cedilla", '\u{327}'), ("ogonek", '\u{328}'), ("macron", '\u{304}'), ("acute", '\u{301}'), ("grave", '\u{300}'), ("tilde", '\u{303}'), ("caron", '\u{30c}'), ("breve", '\u{306}'), ("ring", '\u{30a}')];
    if first.is_ascii_alphabetic() { let (mut r, mut s) = (&n[1..], String::from(first)); while let Some((a, c)) = ON.iter().find(|(a, _)| r.starts_with(a)) { s.push(*c); r = &r[a.len()..] } if r.is_empty() { return Some(s.nfc().collect()) } if r == "small" || r == "oldstyle" { return Some(first.to_ascii_lowercase().into()) } }
    if let Some(d) = n.strip_suffix("oldstyle").or(n.strip_suffix("superior")).or(n.strip_suffix("inferior")) { return glyph(d) } None
}

// ---------- the table made for copying ----------
#[derive(Default)] struct Map { one: HashMap<u32, Rc<str>>, runs: Vec<(u32, u32, u32)>, /** how many bytes a code takes, and between what */ sizes: Vec<(usize, u32, u32)> }
fn utf16(s: &[u8]) -> String { if s.len() == 1 { return (s[0] as char).into() } let u: Vec<u16> = s.chunks_exact(2).map(|c| (c[0] as u16) << 8 | c[1] as u16).collect(); String::from_utf16_lossy(&u) }
fn int(s: &[u8]) -> u32 { s.iter().take(4).fold(0, |v, c| v << 8 | *c as u32) }
impl Map {
    fn read(b: &[u8]) -> Map {
        let mut m = Map::default(); let mut l = Lex::new(b, 0, false); let mut a: Vec<Obj> = vec![];
        while let Some(o) = l.next() {
            let Obj::Op(op) = &o else { a.push(o); if a.len() > 100_000 { break } continue };
            let s = |o: &Obj| if let Obj::Str(s) = o { Some(s.clone()) } else { None };
            match &**op {
                "endcodespacerange" => for c in a.chunks_exact(2) { if let (Some(x), Some(y)) = (s(&c[0]), s(&c[1])) { if (1..=4).contains(&x.len()) { m.sizes.push((x.len(), int(&x), int(&y))) } } },
                "endbfchar" => for c in a.chunks_exact(2) { if let Some(x) = s(&c[0]) { let t = match &c[1] { Obj::Str(y) => utf16(y), Obj::Name(n) => glyph(n).unwrap_or_default(), _ => continue }; m.one.insert(int(&x), t.into()); } },
                "endbfrange" => for c in a.chunks_exact(3) {
                    let (Some(x), Some(y)) = (s(&c[0]), s(&c[1])) else { continue }; let (x, y) = (int(&x), int(&y)); if y < x { continue }
                    match &c[2] { Obj::Arr(v) => for (i, o) in v.iter().enumerate() { if let Some(t) = s(o) { m.one.insert(x.wrapping_add(i as u32), utf16(&t).into()); } }
                        Obj::Str(t) => { let t = utf16(t); let mut cs = t.chars(); match (cs.next(), cs.next()) { (Some(c), None) => m.runs.push((x, y, c as u32)), (Some(_), _) if y - x < 256 => { let last = t.chars().last().unwrap(); let head = &t[..t.len() - last.len_utf8()]; for i in 0..=y - x { if let Some(c) = char::from_u32(last as u32 + i) { m.one.insert(x + i, format!("{head}{c}").into()); } } } _ => {} } } _ => {} }
                },
                "begincodespacerange" | "beginbfchar" | "beginbfrange" => {} _ => { a.clear(); continue }
            }
            a.clear();
        }
        m.runs.sort_unstable(); m
    }
    fn get(&self, c: u32) -> Option<Rc<str>> {
        if let Some(s) = self.one.get(&c) { return Some(s.clone()).filter(|s| sound(s)) } let i = self.runs.partition_point(|r| r.0 <= c);
        self.runs[..i].iter().rev().take(4).find(|r| c <= r.1).and_then(|r| char::from_u32(r.2 + (c - r.0))).map(|c| c.to_string().into()).filter(|s: &Rc<str>| sound(s))
    }
}
/// Letters a person can read: not a hole, not a sign that only this font knows.
fn sound(s: &str) -> bool { !s.is_empty() && s.chars().all(|c| !(c.is_control() && !matches!(c, '\t' | '\n' | '\r')) && c != LOST && !('\u{e000}'..='\u{f8ff}').contains(&c)) }

// ---------- inside the fonts ----------
fn u16at(b: &[u8], p: usize) -> usize { b.get(p..p + 2).map_or(0, |x| (x[0] as usize) << 8 | x[1] as usize) }
fn u32at(b: &[u8], p: usize) -> usize { u16at(b, p) << 16 | u16at(b, p + 2) }
/// A TrueType font: which glyph each code draws, and which letter each glyph is.
struct Face { by: HashMap<u32, u32>, back: HashMap<u32, char> }
fn face(b: &[u8]) -> Face {
    let mut f = Face { by: HashMap::new(), back: HashMap::new() }; let n = u16at(b, 4).min(64); let table = |t: &[u8]| (0..n).map(|i| 12 + 16 * i).find(|p| b.get(*p..p + 4) == Some(t)).map(|p| u32at(b, p + 8));
    if let Some(c) = table(b"cmap") {
        let mut subs: Vec<(usize, usize, usize)> = (0..u16at(b, c + 2).min(32)).map(|i| { let p = c + 4 + 8 * i; (u16at(b, p), u16at(b, p + 2), c + u32at(b, p + 4)) }).collect(); subs.sort_by_key(|s| match (s.0, s.1) { (3, 10) => 0, (3, 1) => 1, (0, _) => 2, (3, 0) => 3, _ => 4 });
        for (pl, en, p) in subs {
            let mut add = |code: u32, g: u32| { if g == 0 { return } match (pl, en) { (3, 0) => { f.by.entry(code & 0xff).or_insert(g); if !(0xf000..0xf100).contains(&code) { if let Some(ch) = char::from_u32(code) { f.back.entry(g).or_insert(ch); } } } (1, _) => { f.by.entry(code).or_insert(g); if let Some(ch) = u8::try_from(code).ok().and_then(|c| coded(1, c)) { f.back.entry(g).or_insert(ch); } } _ => { if let Some(ch) = char::from_u32(code).filter(|c| sound(&c.to_string())) { let e = f.back.entry(g).or_insert(ch); if ch < *e && ch > ' ' && (*e as u32) > 0xff { *e = ch } } } } };
            match u16at(b, p) {
                0 => for c in 0..256 { add(c as u32, b.get(p + 6 + c).copied().unwrap_or(0) as u32) },
                4 => { let n = u16at(b, p + 6) / 2; for i in 0..n { let (e, s, d, r) = (u16at(b, p + 14 + 2 * i), u16at(b, p + 16 + 2 * (n + i)), u16at(b, p + 16 + 2 * (2 * n + i)), u16at(b, p + 16 + 2 * (3 * n + i))); if e < s { continue } for c in s..=e { if c == 0xffff { break } let g = if r == 0 { c + d & 0xffff } else { let g = u16at(b, p + 16 + 2 * (3 * n + i) + r + 2 * (c - s)); if g == 0 { 0 } else { g + d & 0xffff } }; add(c as u32, g as u32) } } }
                6 => { let s = u16at(b, p + 6); for i in 0..u16at(b, p + 8) { add((s + i) as u32, u16at(b, p + 10 + 2 * i) as u32) } }
                12 => for i in 0..u32at(b, p + 12).min(20_000) { let q = p + 16 + 12 * i; let (s, e, g) = (u32at(b, q), u32at(b, q + 4), u32at(b, q + 8)); if e < s || e - s > 0xffff { continue } for c in s..=e { add(c as u32, (g + c - s) as u32) } },
                _ => {}
            }
        }
    }
    if let Some(p) = table(b"post").filter(|p| u32at(b, *p) == 0x20000) { // the names of the glyphs, for those no code leads to
        let n = u16at(b, p + 32); let mut own = vec![]; let mut q = p + 34 + 2 * n; while let Some(&l) = b.get(q) { own.push(q + 1..(q + 1 + l as usize).min(b.len())); q += 1 + l as usize; if own.len() > 0xffff { break } }
        for g in 0..n { let i = u16at(b, p + 34 + 2 * g); let c = match i { 0..=2 => None, 3..=97 => Some((29 + i) as u8 as char), 98..=225 => coded(1, (i + 30) as u8), 226..=257 => None, _ => own.get(i - 258).and_then(|r| std::str::from_utf8(&b[r.clone()]).ok()).and_then(glyph).and_then(|s| s.chars().next()) }; if let Some(c) = c.filter(|c| *c != ' ') { f.back.entry(g as u32).or_insert(c); } }
    }
    f
}
/// The list of a Type 1 font: "dup 65 /A put", before the part that is scrambled.
fn list1(b: &[u8]) -> HashMap<u8, String> {
    let end = b.windows(5).position(|w| w == b"eexec").unwrap_or(b.len()); let mut l = Lex::new(&b[..end], 0, false); let mut m = HashMap::new(); let (mut x, mut y) = (Obj::Nil, Obj::Nil);
    while let Some(o) = l.next() { if let (Obj::Op(op), Obj::Num(c), Obj::Name(n)) = (&o, &x, &y) { if &**op == "put" && *c >= 0.0 && *c < 256.0 { m.insert(*c as u8, n.to_string()); } } x = y; y = o }
    m
}
/// The same list in a compact font (CFF), and the name of each glyph.
struct Compact { code: HashMap<u8, String>, glyph: Vec<String>, cid: bool }
fn compact(b: &[u8]) -> Option<Compact> {
    let index = |p: usize| -> Option<(Vec<std::ops::Range<usize>>, usize)> {
        let n = u16at(b, p); if n == 0 { return Some((vec![], p + 2)) } let z = *b.get(p + 2)? as usize; if !(1..=4).contains(&z) { return None }
        let off = |i: usize| (0..z).fold(0usize, |v, k| v << 8 | b.get(p + 3 + i * z + k).copied().unwrap_or(0) as usize); let base = p + 2 + (n + 1) * z; let v = (0..n).map(|i| { let (s, e) = (base + off(i), base + off(i + 1)); s.min(b.len())..e.clamp(s.min(b.len()), b.len()) }).collect(); Some((v, base + off(n)))
    };
    let (_, p) = index(*b.get(2)? as usize)?; let (tops, p) = index(p)?; let (strs, _) = index(p)?; let top = &b[tops.first()?.clone()];
    let (mut d, mut st, mut i): (HashMap<u16, Vec<i64>>, Vec<i64>, usize) = (HashMap::new(), vec![], 0);
    while i < top.len() { let c = top[i] as i64; i += 1; match c { 0..=21 => { let k = if c == 12 { i += 1; 1200 + top.get(i - 1).copied().unwrap_or(0) as u16 } else { c as u16 }; d.insert(k, std::mem::take(&mut st)); } 28 => { st.push(u16at(top, i) as u16 as i16 as i64); i += 2 } 29 => { st.push(u32at(top, i) as u32 as i32 as i64); i += 4 } 30 => { while i < top.len() { let x = top[i]; i += 1; if x & 15 == 15 || x >> 4 == 15 { break } } st.push(0) } 32..=246 => st.push(c - 139), 247..=250 => { st.push((c - 247) * 256 + top.get(i).copied().unwrap_or(0) as i64 + 108); i += 1 } 251..=254 => { st.push(-(c - 251) * 256 - top.get(i).copied().unwrap_or(0) as i64 - 108); i += 1 } _ => {} } }
    let one = |k: u16| d.get(&k).and_then(|v| v.first()).copied().unwrap_or(0).max(0) as usize; let cid = d.contains_key(&1230); let n = index(one(17))?.0.len();
    static STD: OnceLock<Vec<&str>> = OnceLock::new(); let std = STD.get_or_init(|| include_str!("cff.txt").split_ascii_whitespace().collect());
    let name = |s: usize| std.get(s).map(|s| s.to_string()).or_else(|| strs.get(s.checked_sub(391)?).map(|r| String::from_utf8_lossy(&b[r.clone()]).into())).unwrap_or_default();
    let mut sid = vec![0usize]; let cs = one(15);
    if cs <= 2 { sid = (0..n).collect() } else { let mut p = cs + 1; match *b.get(cs)? { 0 => while sid.len() < n { sid.push(u16at(b, p)); p += 2 }, k => while sid.len() < n && p < b.len() { let s = u16at(b, p); let l = if k == 1 { p += 3; b.get(p - 1).copied().unwrap_or(0) as usize } else { p += 4; u16at(b, p - 2) }; for i in 0..=l { sid.push(s + i) } } } }
    let glyph: Vec<String> = if cid { vec![] } else { sid.iter().take(n).map(|s| name(*s)).collect() }; let mut code = HashMap::new(); let e = one(16);
    if e <= 1 { for c in 32..=255u8 { if let Some(ch) = coded(0, c) { code.insert(c, ch.to_string()); } } } else if !cid {
        let k = *b.get(e)?; let m = b.get(e + 1).copied().unwrap_or(0) as usize; let mut p = e + 2; let mut g = 1;
        if k & 127 == 0 { for _ in 0..m { if let (Some(c), Some(n)) = (b.get(p), glyph.get(g)) { code.insert(*c, n.clone()); } p += 1; g += 1 } } else { for _ in 0..m { let (s, l) = (b.get(p).copied().unwrap_or(0), b.get(p + 1).copied().unwrap_or(0)); for i in 0..=l { if let Some(n) = glyph.get(g) { code.insert(s.wrapping_add(i), n.clone()); } g += 1 } p += 2 } }
        if k & 128 != 0 { let m = b.get(p).copied().unwrap_or(0) as usize; for i in 0..m { if let Some(c) = b.get(p + 1 + 3 * i) { code.insert(*c, name(u16at(b, p + 2 + 3 * i))); } } }
    }
    Some(Compact { code, glyph, cid })
}

// ---------- a font of the file ----------
/// Widths of the fonts every reader has, for the files that do not give them: from the space to the tilde.
const HELV: [u16; 95] = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584];
const TIMES: [u16; 95] = [250, 333, 408, 500, 500, 833, 778, 180, 333, 333, 500, 564, 250, 333, 250, 278, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 278, 278, 564, 564, 564, 444, 921, 722, 667, 667, 722, 611, 556, 722, 722, 333, 389, 722, 611, 889, 722, 722, 556, 722, 667, 556, 611, 722, 722, 944, 722, 722, 611, 333, 278, 333, 469, 500, 333, 444, 500, 444, 500, 444, 333, 500, 500, 278, 278, 500, 278, 778, 500, 500, 500, 500, 333, 389, 278, 500, 500, 722, 500, 500, 444, 480, 200, 480, 541];
impl Font {
    pub fn load(f: &File, d: &Dict) -> Font {
        let sub = f.key(d, "Subtype"); let kind = sub.name().unwrap_or(""); let base = f.key(d, "BaseFont"); let base = base.name().unwrap_or("").to_string(); let map = match f.key(d, "ToUnicode") { Obj::Stream(s) => Map::read(&f.data(&s)), _ => Map::default() };
        let mut o = Font { wide: kind == "Type0", one: vec![], map, ucs2: false, back: HashMap::new(), gids: None, w: vec![], ws: HashMap::new(), dw: 0.5, bold: false, unit: 0.001, shift: 0, down: false }; let low = base.to_lowercase(); o.bold = ["bold", "black", "heavy", "semibold", "demi"].iter().any(|b| low.contains(b)) || low.contains("cmbx");
        if o.wide { o.wide_from(f, d) } else { o.small_from(f, d, kind, &low) } o
    }
    fn wide_from(&mut self, f: &File, d: &Dict) {
        let k = f.key(d, "DescendantFonts"); let k = f.get(k.arr().first().unwrap_or(&k)); let Some(k) = k.dict() else { return };
        let enc = f.key(d, "Encoding"); match &enc { Obj::Name(n) => { self.ucs2 = n.contains("UCS2") || n.contains("UTF16"); self.down = n.ends_with("-V") } Obj::Stream(s) => { let m = Map::read(&f.data(s)); if self.map.sizes.is_empty() || !m.sizes.is_empty() { self.map.sizes = m.sizes } } _ => {} } if matches!(enc, Obj::Name(_)) { self.map.sizes.clear() }
        self.dw = f.key(k, "DW").num().unwrap_or(1000.0) as f32 / 1000.0; let w = f.key(k, "W"); let w = w.arr(); let mut i = 0;
        while i + 1 < w.len() && self.ws.len() < 70_000 { let Some(a) = f.get(&w[i]).num() else { break }; match f.get(&w[i + 1]) { Obj::Arr(v) => { for (j, x) in v.iter().enumerate() { if let Some(x) = f.get(x).num() { self.ws.insert(a as u32 + j as u32, x as f32 / 1000.0); } } i += 2 } Obj::Num(b) => { let x = w.get(i + 2).and_then(|o| f.get(o).num()).unwrap_or(0.0) as f32 / 1000.0; for c in a as u32..=(b as u32).min(a as u32 + 70_000) { self.ws.insert(c, x); } i += 3 } _ => break } }
        // glyphs in the order Adobe gave them start at the space, those of most other fonts three places later
        let si = f.key(k, "CIDSystemInfo"); let ord = si.dict().map(|d| f.key(d, "Ordering")); self.shift = match &ord { Some(Obj::Str(s)) if [&b"Japan1"[..], b"GB1", b"CNS1", b"Korea1", b"KR"].contains(&&s[..]) => 31, _ => 29 };
        let fd = f.key(k, "FontDescriptor"); let Some(fd) = fd.dict() else { return }; self.bold |= f.key(fd, "FontWeight").num().unwrap_or(0.0) >= 600.0; if !self.map.one.is_empty() && self.map.one.len() + self.map.runs.len() > 3 || self.ucs2 { return }
        if let Obj::Stream(s) = f.key(fd, "FontFile2") { self.back = face(&f.data(&s)).back; if let Obj::Stream(s) = f.key(k, "CIDToGIDMap") { self.gids = Some(f.data(&s)) } }
        else if let Obj::Stream(s) = f.key(fd, "FontFile3") { let b = f.data(&s); if b.starts_with(b"OTTO") || b.starts_with(&[0, 1, 0, 0]) { self.back = face(&b).back } else if let Some(c) = compact(&b).filter(|c| !c.cid) { self.back = c.glyph.iter().enumerate().filter_map(|(i, n)| Some((i as u32, glyph(n)?.chars().next()?))).collect() } }
    }
    fn small_from(&mut self, f: &File, d: &Dict, kind: &str, low: &str) {
        let fd = f.key(d, "FontDescriptor"); let none = Dict::new(); let fd = fd.dict().unwrap_or(&none); let flags = f.key(fd, "Flags").num().unwrap_or(0.0) as u32; self.bold |= f.key(fd, "FontWeight").num().unwrap_or(0.0) >= 600.0 || flags & 1 << 18 != 0;
        let enc = f.key(d, "Encoding"); let named = |o: &Obj| match o.name() { Some("WinAnsiEncoding") => Some(2), Some("MacRomanEncoding") => Some(1), Some("StandardEncoding") => Some(0), _ => None };
        let (table, diff) = match &enc { Obj::Dict(e) => (named(&f.key(e, "BaseEncoding")), f.key(e, "Differences")), o => (named(o), Obj::Nil) }; let mut names: HashMap<u8, String> = HashMap::new(); let mut c = 0usize;
        for o in diff.arr() { match f.get(o) { Obj::Num(n) => c = n.max(0.0) as usize, Obj::Name(n) => { if c < 256 { names.insert(c as u8, n.to_string()); } c += 1 } _ => {} } }
        // the list inside the font, when the file does not give a table of its own
        let mut inner: HashMap<u8, String> = HashMap::new(); let mut gl: Option<Face> = None;
        if self.map.one.len() + self.map.runs.len() < 2 || table.is_none() { for k in ["FontFile", "FontFile3", "FontFile2"] { if let Obj::Stream(s) = f.key(fd, k) { let b = f.data(&s); match k { "FontFile" => inner = list1(&b), "FontFile3" if !b.starts_with(b"OTTO") => inner = compact(&b).map(|c| c.code).unwrap_or_default(), _ => gl = Some(face(&b)) } } } }
        let symbol = low.contains("symbol") && gl.is_none() && inner.is_empty(); let bats = low.contains("dingbats") || low.contains("wingdings") || low.contains("webdings");
        self.one = (0..=255u8).map(|c| {
            let s = self.map.get(c as u32).map(|s| s.to_string())
                .or_else(|| names.get(&c).and_then(|n| glyph(n)))
                .or_else(|| inner.get(&c).filter(|_| table.is_none()).and_then(|n| glyph(n)))
                .or_else(|| gl.as_ref().filter(|_| table.is_none() || flags & 4 != 0).and_then(|g| g.back.get(g.by.get(&(c as u32))?)).map(|c| c.to_string()))
                .or_else(|| if symbol { coded(3, c) } else { coded(table.unwrap_or(if gl.is_some() || kind == "TrueType" { 2 } else { 0 }), c) }.map(|c| c.to_string()))
                .or_else(|| inner.get(&c).and_then(|n| glyph(n))).or_else(|| coded(2, c).map(|c| c.to_string()));
            if bats && self.map.one.is_empty() { return if c > 32 { "•" } else { " " }.into() } s.unwrap_or_else(|| if c < 32 { LOST.into() } else { String::new() }).into()
        }).collect();
        if kind == "Type3" { let m = f.key(d, "FontMatrix"); self.unit = m.arr().first().and_then(|o| f.get(o).num()).map_or(0.001, |x| x.abs() as f32) }
        let first = f.key(d, "FirstChar").num().unwrap_or(0.0).max(0.0) as usize; let miss = f.key(fd, "MissingWidth").num().unwrap_or(0.0) as f32; let w = f.key(d, "Widths"); self.w = vec![miss; 256];
        if miss == 0.0 { let t = low.contains("times") || low.contains("serif") || low.contains("roman"); for c in 0..256 { let i = self.one[c].chars().next().and_then(|c| (c as usize).checked_sub(32)).filter(|i| *i < 95); self.w[c] = if low.contains("courier") { 600.0 } else { i.map_or(556.0, |i| if t { TIMES[i] } else { HELV[i] } as f32) } } }
        for (i, x) in w.arr().iter().enumerate().take(256) { if let (Some(x), true) = (f.get(x).num(), first + i < 256) { self.w[first + i] = x as f32 } }
    }
    /// Every code of a text: its letters, its width for a size of one, and whether it is the space that `Tw` widens.
    pub fn each(&self, s: &[u8], mut on: impl FnMut(Rc<str>, f32, bool)) {
        if !self.wide { for c in s { on(self.one[*c as usize].clone(), self.w[*c as usize] * self.unit, *c == 32) } return }
        let mut i = 0;
        while i < s.len() {
            let mut n = 2; if !self.map.sizes.is_empty() { n = (1..=4).find(|n| i + n <= s.len() && self.map.sizes.iter().any(|z| { let v = int(&s[i..i + n]); z.0 == *n && (0..*n).all(|k| { let sh = 8 * k as u32; let (a, lo, hi) = (v >> sh & 255, z.1 >> sh & 255, z.2 >> sh & 255); a >= lo && a <= hi }) })).unwrap_or(self.map.sizes[0].0) }
            let e = (i + n).min(s.len()); let c = int(&s[i..e]); i = e; let t = self.map.get(c).or_else(|| if self.ucs2 { char::from_u32(c).map(|c| c.to_string().into()) } else { let g = match &self.gids { Some(m) => u16at(m, 2 * c as usize) as u32, None => c }; self.back.get(&g).copied().or_else(|| if (32..127).contains(&(c + self.shift)) { char::from_u32(c + self.shift) } else if self.shift == 29 && (98..226).contains(&c) { coded(1, (c + 30) as u8) } else { None }).map(|c| c.to_string().into()) });
            on(t.unwrap_or_else(|| if c == 0 { "" } else { "\u{FFFD}" }.into()), self.ws.get(&c).copied().unwrap_or(self.dw), n == 1 && c == 32)
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn names_of_glyphs() {
        for (n, s) in [("eacute", "é"), ("Abreveacute", "Ắ"), ("f_i", "fi"), ("fi", "fi"), ("uni20AC", "€"), ("u1F600", "😀"), ("one.oldstyle", "1"), ("sevenoldstyle", "7"), ("afii10017", "А"), ("quoteright", "’"), ("Scommaaccent", "Ș"), ("A", "A"), ("germandbls", "ß")] { assert_eq!(glyph(n).as_deref(), Some(s), "{n}") }
        assert_eq!(glyph(".notdef"), None); assert_eq!(glyph("nonsense"), None);
    }
}
