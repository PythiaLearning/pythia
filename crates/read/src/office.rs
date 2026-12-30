//! Word, Excel and PowerPoint, the same three from LibreOffice, and books.
use crate::{tags::{attr, html, plain, Tags, Tok}, zip::Zip, Builder, Unit};
use std::collections::HashMap;

/// What a folder of the box says of its files: "rId3" is "slides/slide1.xml".
fn links(z: &Zip, of: &str) -> HashMap<String, String> {
    let (dir, file) = of.rsplit_once('/').unwrap_or(("", of)); let r = z.text(&format!("{dir}{}_rels/{file}.rels", if dir.is_empty() { "" } else { "/" })).unwrap_or_default();
    Tags::new(&r).filter_map(|t| if let Tok::Open(n, a, _) = t { if n == "relationship" { return Some((attr(a, "Id")?, path(dir, &attr(a, "Target")?))) } None } else { None }).collect()
}
fn path(dir: &str, p: &str) -> String { let mut v: Vec<&str> = if p.starts_with('/') { vec![] } else { dir.split('/').filter(|x| !x.is_empty()).collect() }; for x in p.split('/') { match x { "" | "." => {} ".." => { v.pop(); } x => v.push(x) } } v.join("/") }

// ---------- Word ----------
struct Level { start: u32, bullet: bool, letters: char, text: String }
/// The numbers Word puts in front of its paragraphs are not in their text: "3.2" has to be counted again.
struct Numbers { of: HashMap<String, String>, kinds: HashMap<String, HashMap<usize, Level>>, at: HashMap<String, [u32; 9]> }
impl Numbers {
    fn read(x: &str) -> Numbers {
        let mut n = Numbers { of: HashMap::new(), kinds: HashMap::new(), at: HashMap::new() }; let (mut kind, mut num, mut lvl) = (String::new(), String::new(), 0);
        for t in Tags::new(x) { if let Tok::Open(t, a, _) = t { let v = || attr(a, "val").unwrap_or_default(); match &*t {
            "abstractnum" => kind = attr(a, "abstractNumId").unwrap_or_default(), "num" => num = attr(a, "numId").unwrap_or_default(), "abstractnumid" => { n.of.insert(num.clone(), v()); }
            "lvl" => { lvl = attr(a, "ilvl").and_then(|v| v.parse().ok()).unwrap_or(0).min(8); n.kinds.entry(kind.clone()).or_default().insert(lvl, Level { start: 1, bullet: false, letters: '1', text: String::new() }); }
            "start" | "numfmt" | "lvltext" => if let Some(l) = n.kinds.get_mut(&kind).and_then(|k| k.get_mut(&lvl)) { match &*t { "start" => l.start = v().parse().unwrap_or(1), "lvltext" => l.text = v(), _ => match &*v() { "bullet" | "none" => l.bullet = true, "lowerLetter" => l.letters = 'a', "upperLetter" => l.letters = 'A', "lowerRoman" => l.letters = 'i', "upperRoman" => l.letters = 'I', _ => {} } } }, _ => {}
        } } } n
    }
    fn next(&mut self, num: &str, lvl: usize) -> String {
        let lvl = lvl.min(8); let Some(k) = self.of.get(num) else { return String::new() }; let Some(ls) = self.kinds.get(k) else { return String::new() }; let Some(l) = ls.get(&lvl) else { return String::new() }; if l.bullet { return "• ".into() }
        let at = self.at.entry(k.clone()).or_insert([0; 9]); for i in 0..=lvl { let s = ls.get(&i).map_or(1, |l| l.start); if at[i] == 0 { at[i] = s } else if i == lvl { at[i] += 1 } } for a in &mut at[lvl + 1..] { *a = 0 }
        let mut o = l.text.clone(); for (i, a) in at.iter().enumerate().take(lvl + 1) { o = o.replace(&format!("%{}", i + 1), &count(*a, ls.get(&i).map_or('1', |l| l.letters))) } if o.is_empty() { o } else { o + " " }
    }
}
fn count(n: u32, how: char) -> String {
    let s = match how { 'a' | 'A' => { let k = n.max(1) - 1; ((b'a' + (k % 26) as u8) as char).to_string().repeat((k / 26 + 1).min(5) as usize) } 'i' | 'I' => { let (mut n, mut o) = (n.min(4000), String::new()); for (v, s) in [(1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")] { while n >= v { o += s; n -= v } } o } _ => return n.to_string() }; if how.is_uppercase() { s.to_uppercase() } else { s }
}
pub fn docx(z: &Zip, b: &mut Builder) {
    // which styles are titles, whatever they are called in the language of the person's Word
    let mut style: HashMap<String, (u8, String, usize)> = HashMap::new(); let st = z.text("word/styles.xml").unwrap_or_default(); let mut id = String::new(); let mut on: HashMap<String, String> = HashMap::new();
    for t in Tags::new(&st) { if let Tok::Open(n, a, _) = t { let v = || attr(a, "val").unwrap_or_default(); match &*n { "style" => id = attr(a, "styleId").unwrap_or_default(), "basedon" => { on.insert(id.clone(), v()); } "name" => { let n = v().to_lowercase(); let h = if n == "title" { 1 } else { n.strip_prefix("heading ").and_then(|x| x.parse().ok()).unwrap_or(0) }; style.entry(id.clone()).or_default().0 = h } "outlinelvl" => { let s = style.entry(id.clone()).or_default(); if s.0 == 0 { s.0 = v().parse::<u8>().map_or(0, |l| if l < 9 { l + 1 } else { 0 }) } } "numid" => style.entry(id.clone()).or_default().1 = v(), "ilvl" => style.entry(id.clone()).or_default().2 = v().parse().unwrap_or(0), _ => {} } } }
    let level = |s: &str| { let mut s = s.to_string(); for _ in 0..8 { if let Some(h) = style.get(&s).map(|x| x.0).filter(|h| *h > 0) { return h.min(6) } match on.get(&s) { Some(p) => s = p.clone(), None => break } } 0 };
    let mut nums = Numbers::read(&z.text("word/numbering.xml").unwrap_or_default()); let x = z.text("word/document.xml").unwrap_or_default(); let drawn = x.contains("lastRenderedPageBreak");
    let (mut text, mut head, mut num, mut lvl, mut deep, mut turn, mut cell, mut own) = (false, 0, String::new(), None, 0, 0, 0, String::new()); let mut t = Tags::new(&x);
    while let Some(k) = t.next() {
        match k {
            Tok::Open(n, a, closed) => { let v = || attr(a, "val").unwrap_or_default(); match &*n {
                "p" if !closed => { deep += 1; if deep == 1 { head = 0; num.clear(); lvl = None; own.clear() } else { b.push(" ") } } "pstyle" => { let s = v(); head = level(&s); if let Some(x) = style.get(&s) { if !x.1.is_empty() { num = x.1.clone(); lvl = Some(x.2) } } }
                "ilvl" => lvl = v().parse().ok(), "numid" => num = v(), "t" => { text = !closed; if !num.is_empty() && num != "0" { own = nums.next(&num, lvl.unwrap_or(0)); b.push(&own); num.clear() } } "tab" if deep > 0 => b.push(" "), "cr" => b.push(" "),
                "br" => if attr(a, "type").as_deref() == Some("page") { turn += !drawn as usize } else { b.push("\n") }, "lastrenderedpagebreak" => turn += 1, "nobreakhyphen" => b.push("-"),
                "fallback" if !closed => t.past("fallback"), "tr" => { b.row(); cell = 0 } "tc" => { if cell > 0 { b.push(" | ") } cell += 1 } "tbl" => { b.end(0) } _ => {}
            } }
            Tok::Close(n) => match &*n { "t" => text = false, "p" => { deep = (deep - 1i32).max(0); if deep == 0 { if cell > 0 { b.push(" ") } else { b.end(head) } for _ in 0..std::mem::take(&mut turn) { b.turn() } } } "tbl" => { b.end(0); cell = 0 } _ => {} },
            Tok::Text(x) => if text { b.push(&plain(x)) }
        }
    }
    b.end(0); if b.pages() > 1 { b.unit = Unit::Page }
    if let Some(f) = z.text("word/footnotes.xml") { let mut text = false; for t in Tags::new(&f) { match t { Tok::Open(n, _, c) if n == "t" => text = !c, Tok::Close(n) => { if n == "t" { text = false } if n == "footnote" { b.end(0) } } Tok::Text(x) if text => b.push(&plain(x)), _ => {} } } b.end(0) }
}

// ---------- LibreOffice ----------
pub fn open_document(z: &Zip, b: &mut Builder, kind: Unit) {
    let x = z.text("content.xml").unwrap_or_default(); let mut t = Tags::new(&x); let (mut head, mut deep, mut cells, mut inside, mut gap) = (0, 0, 0usize, false, 0usize); let mut soft = false; if kind != Unit::Page { b.unit = kind }
    while let Some(k) = t.next() {
        match k {
            Tok::Open(n, a, closed) => match &*n {
                "tracked-changes" | "annotation" | "font-face-decls" | "automatic-styles" | "forms" | "notes" if !closed => t.past(&n),
                "h" | "p" if !closed => { deep += 1; if deep == 1 { head = if n == "h" { attr(a, "outline-level").and_then(|v| v.parse::<u8>().ok()).unwrap_or(1).clamp(1, 6) } else { 0 } } else { b.push(" ") } }
                "s" => b.push(&" ".repeat(attr(a, "c").and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).min(20))), "tab" => b.push(" "), "line-break" => b.push("\n"), "soft-page-break" => { soft = true; b.turn() } "list-item" => b.push("• "), "note-body" => b.push(" ("),
                "table" if kind == Unit::Sheet => { b.end(0); b.turn_to(attr(a, "name").as_deref()) } "table-row" => { b.row(); cells = 0; gap = 0; inside = true }
                "table-cell" | "covered-table-cell" => { let many = attr(a, "number-columns-repeated").and_then(|v| v.parse::<usize>().ok()).unwrap_or(1); if closed { gap += many } else { if cells > 0 { for _ in 0..(gap + 1).min(30) { b.push(" | ") } } gap = many - many.min(1); cells += 1 } }
                "page" if kind == Unit::Slide => { b.end(0); b.turn_to(None) } _ => {}
            },
            Tok::Close(n) => match &*n { "h" | "p" => { deep = (deep - 1i32).max(0); if deep == 0 { if inside { b.push(" ") } else { b.end(head) } } } "table" => { b.end(0); inside = false } "note-body" => b.push(") "), _ => {} },
            Tok::Text(x) => if deep > 0 { b.push(&plain(x)) }
        }
    }
    b.end(0); if kind == Unit::Page && soft { b.unit = Unit::Page }
}

// ---------- PowerPoint ----------
pub fn pptx(z: &Zip, b: &mut Builder) {
    b.unit = Unit::Slide; let l = links(z, "ppt/presentation.xml"); let p = z.text("ppt/presentation.xml").unwrap_or_default();
    let mut list: Vec<String> = Tags::new(&p).filter_map(|t| if let Tok::Open(n, a, _) = t { if n == "sldid" { return a.split_once("r:id").and_then(|x| attr(&format!(" r:id{}", x.1), "id")).and_then(|i| l.get(&i).cloned()) } None } else { None }).collect();
    if list.is_empty() { list = z.list.iter().map(|e| e.0.clone()).filter(|n| n.starts_with("ppt/slides/slide")).collect(); list.sort_by_key(|n| (n.len(), n.clone())) }
    for s in list {
        b.end(0); b.turn_to(None); let x = z.text(&s).unwrap_or_default(); let (mut text, mut head, mut cells) = (false, 0, 0);
        for t in Tags::new(&x) { match t {
            Tok::Open(n, a, closed) => match &*n { "sp" => head = 0, "ph" => if matches!(attr(a, "type").as_deref(), Some("title" | "ctrTitle")) { head = 2 }, "t" => text = !closed, "br" => b.push(" "), "tr" => { b.row(); cells = 0 } "tc" => { if cells > 0 { b.push(" | ") } cells += 1 } _ => {} },
            Tok::Close(n) => match &*n { "t" => text = false, "p" => if cells > 0 { b.push(" ") } else { b.end(head) }, "tbl" => { b.end(0); cells = 0 } _ => {} }, Tok::Text(x) => if text { b.push(&plain(x)) }
        } }
    }
    b.end(0)
}

// ---------- Excel ----------
/// Days since the last day of 1899, as a date. Excel counts them so.
fn date(v: f64) -> String { let (d, s) = (v.floor() as i64, ((v - v.floor()) * 1440.0).round() as i64); let z = d - 25569 + 719468; let era = z.div_euclid(146097); let doe = z.rem_euclid(146097); let y = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; let doy = doe - (365 * y + y / 4 - y / 100); let m = (5 * doy + 2) / 153; let (day, mon) = (doy - (153 * m + 2) / 5 + 1, if m < 10 { m + 3 } else { m - 9 }); let year = y + era * 400 + (mon <= 2) as i64; let t = format!("{:02}:{:02}", s / 60 % 24, s % 60); if d == 0 { t } else if s == 0 { format!("{year}-{mon:02}-{day:02}") } else { format!("{year}-{mon:02}-{day:02} {t}") } }
pub fn number(v: f64) -> String { if v == v.trunc() && v.abs() < 1e15 { format!("{v:.0}") } else { let s = format!("{v:.6}"); if v.abs() < 1e-4 { format!("{v}") } else { s.trim_end_matches('0').trim_end_matches('.').into() } } }
pub fn xlsx(z: &Zip, b: &mut Builder) {
    b.unit = Unit::Sheet; let mut words: Vec<String> = vec![]; let mut text = false;
    for t in Tags::new(&z.text("xl/sharedStrings.xml").unwrap_or_default()) { match t { Tok::Open(n, _, c) => match &*n { "si" => words.push(String::new()), "t" => text = !c, "rph" => text = false, _ => {} }, Tok::Close(n) if n == "t" => text = false, Tok::Text(x) if text => if let Some(w) = words.last_mut() { *w += &plain(x) }, _ => {} } }
    // how each kind of cell is shown: 1 for a date, 2 for a percentage
    let mut own: HashMap<u32, u8> = HashMap::new(); let mut how: Vec<u8> = vec![]; let mut cells = false;
    for t in Tags::new(&z.text("xl/styles.xml").unwrap_or_default()) { match t { Tok::Open(n, a, _) => match &*n { "numfmt" => { let c = attr(a, "formatCode").unwrap_or_default().to_lowercase(); let mut q = false; let bare: String = c.chars().filter(|c| { if *c == '"' || *c == '[' || *c == ']' { q = !q; return false } !q }).collect(); if let Some(i) = attr(a, "numFmtId").and_then(|i| i.parse().ok()) { own.insert(i, if bare.contains('%') { 2 } else if bare.contains(['y', 'd', 'h']) || bare.contains("mm") { 1 } else { 0 }); } } "cellxfs" => cells = true, "xf" if cells => { let i: u32 = attr(a, "numFmtId").and_then(|i| i.parse().ok()).unwrap_or(0); how.push(own.get(&i).copied().unwrap_or(match i { 14..=22 | 45..=47 => 1, 9 | 10 => 2, _ => 0 })) } _ => {} }, Tok::Close(n) if n == "cellxfs" => cells = false, _ => {} } }
    let l = links(z, "xl/workbook.xml"); let w = z.text("xl/workbook.xml").unwrap_or_default();
    for t in Tags::new(&w) {
        let Tok::Open(n, a, _) = t else { continue }; if n != "sheet" { continue } let Some(f) = a.split_once("r:id").and_then(|x| attr(&format!(" r:id{}", x.1), "id")).and_then(|i| l.get(&i).cloned()) else { continue }; b.end(0); b.turn_to(attr(a, "name").as_deref());
        let x = z.text(&f).unwrap_or_default(); let (mut col, mut next, mut kind, mut st, mut v, mut on) = (0usize, 0usize, String::new(), 0usize, String::new(), false);
        for t in Tags::new(&x) { match t {
            Tok::Open(n, a, closed) => match &*n { "row" => { b.row(); next = 0 } "c" => { let r = attr(a, "r").unwrap_or_default(); let c = r.bytes().take_while(|c| c.is_ascii_uppercase()).fold(0usize, |v, c| (v * 26 + (c - b'A') as usize + 1).min(20_000)); col = if c > 0 { c - 1 } else { next }; kind = attr(a, "t").unwrap_or_default(); st = attr(a, "s").and_then(|s| s.parse().ok()).unwrap_or(0); v.clear(); if closed { v.clear() } } "v" | "t" => on = !closed, _ => {} },
            Tok::Close(n) => match &*n { "v" | "t" => on = false, "c" if !v.is_empty() => {
                let s = match &*kind { "s" => v.parse::<usize>().ok().and_then(|i| words.get(i).cloned()).unwrap_or_default(), "b" => if v == "1" { "yes" } else { "no" }.into(), "str" | "inlineStr" | "e" => v.clone(), _ => match v.parse::<f64>() { Ok(x) => match how.get(st) { Some(1) if (0.0..3e6).contains(&x) => date(x), Some(2) => number(x * 100.0) + "%", _ => number(x) }, _ => v.clone() } };
                for _ in next.max(1)..(col + 1).min(next.max(1) + 30) { b.push(" | ") } b.push(&s.replace('\n', " ").replace('|', "¦")); next = col + 1 }, _ => {} },
            Tok::Text(x) => if on { v += &plain(x) }
        } if b.full() { break } }
        b.end(0)
    }
}

// ---------- books ----------
pub fn epub(z: &Zip, b: &mut Builder) {
    let c = z.text("META-INF/container.xml").unwrap_or_default(); let opf = Tags::new(&c).find_map(|t| if let Tok::Open(n, a, _) = t { if n == "rootfile" { return attr(a, "full-path") } None } else { None }).or_else(|| z.list.iter().map(|e| e.0.clone()).find(|n| n.ends_with(".opf"))).unwrap_or_default();
    let o = z.text(&opf).unwrap_or_default(); let dir = opf.rsplit_once('/').map_or("", |x| x.0); let mut files: HashMap<String, String> = HashMap::new(); let mut spine = vec![];
    for t in Tags::new(&o) { if let Tok::Open(n, a, _) = t { match &*n { "item" => if let (Some(i), Some(h)) = (attr(a, "id"), attr(a, "href")) { if attr(a, "properties").map_or(true, |p| !p.contains("nav")) { files.insert(i, path(dir, &h.split('#').next().unwrap_or("").replace("%20", " "))); } }, "itemref" => if let Some(i) = attr(a, "idref") { spine.push(i) }, _ => {} } } }
    let mut list: Vec<String> = spine.iter().filter_map(|i| files.get(i).cloned()).collect(); if list.is_empty() { list = z.list.iter().map(|e| e.0.clone()).filter(|n| n.ends_with("html") || n.ends_with(".htm")).collect() }
    for f in list { if let Some(x) = z.text(&f) { html(&x, b); b.end(0) } if b.full() { break } }
}
