//! Everything that is already text: notes, Markdown, tables, code, and .rtf, which is nearly text.
use crate::{titled, Builder, Unit};

/// The old way Windows wrote letters.
pub fn cp1252(b: &[u8]) -> String { b.iter().map(|&c| old(c)).collect() }
fn old(c: u8) -> char { const HIGH: [char; 32] = ['€', '•', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '•', 'Ž', '•', '•', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '•', 'ž', 'Ÿ']; if (0x80..0xa0).contains(&c) { HIGH[c as usize - 0x80] } else { c as char } }
/// UTF-8, UTF-16 or the old Windows letters, whichever it is.
pub fn decode(b: &[u8]) -> String {
    let wide = |le: bool, b: &[u8]| { let u: Vec<u16> = b.chunks_exact(2).map(|c| if le { c[0] as u16 | (c[1] as u16) << 8 } else { (c[0] as u16) << 8 | c[1] as u16 }).collect(); String::from_utf16_lossy(&u) };
    if let Some(r) = b.strip_prefix(&[0xff, 0xfe]) { return wide(true, r) } if let Some(r) = b.strip_prefix(&[0xfe, 0xff]) { return wide(false, r) } let b = b.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(b);
    let n = b.len().min(2000); if n > 8 { let z = |k: usize| b[..n].iter().skip(k).step_by(2).filter(|c| **c == 0).count() * 5 > n; if z(1) && !z(0) { return wide(true, b) } if z(0) && !z(1) { return wide(false, b) } }
    match std::str::from_utf8(b) { Ok(s) => s.into(), Err(e) if b.len() > 64 && e.valid_up_to() + 4 > b.len() => String::from_utf8_lossy(b).into(), Err(_) => { let l = String::from_utf8_lossy(b); if l.matches('\u{FFFD}').count() * 50 < l.chars().filter(|c| !c.is_ascii()).count() { l.into() } else { cp1252(b) } } }
}
/// Letters, not the inside of a program or of a sound.
pub fn is_text(b: &[u8]) -> bool { let s = decode(&b[..b.len().min(20_000)]); let n = s.chars().count(); n > 0 && s.chars().filter(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t' | '\u{c}' | '\u{1b}') || *c == '\u{FFFD}').count() * 100 <= n }

/// Notes: a blank line between paragraphs. In Markdown `#` makes a title.
pub fn notes(s: &str, md: bool, b: &mut Builder) {
    let s = s.replace("\r\n", "\n").replace('\r', "\n"); let mut code = false;
    for l in s.split('\n') {
        for (i, l) in l.split('\u{c}').enumerate() { // a form feed starts a page
            if i > 0 { b.end(0); b.unit = Unit::Page; b.turn() } let t = l.trim();
            if md && (t.starts_with("```") || t.starts_with("~~~")) { code = !code; b.push(l); b.push("\n"); if !code { b.end(0) } continue } if code { b.push(l); b.push("\n"); continue }
            if md && t.starts_with('#') { let n = t.bytes().take_while(|c| *c == b'#').count(); if n <= 6 && t[n..].starts_with(' ') { b.end(0); b.push(t.trim_matches('#').trim()); b.end(n as u8); continue } }
            if md && !b.is_empty() && t.len() > 2 && (t.bytes().all(|c| c == b'=') || t.bytes().all(|c| c == b'-')) && !b.current().trim().contains('\n') { b.end(if t.starts_with('=') { 1 } else { 2 }); continue }
            if t.is_empty() { let h = !md && titled(b.current().trim(), false); b.end(if h { 3 } else { 0 }) } else { b.push(l.trim_end()); b.push("\n") }
        }
    }
    b.end(0)
}
/// Code, settings, logs: the lines as they are.
pub fn code(s: &str, b: &mut Builder) {
    let s = s.replace("\r\n", "\n"); let long = s.lines().map(|l| l.len()).max().unwrap_or(0) > 4000; let nice = if long && s.trim_start().starts_with(['{', '[']) { serde_json::from_str::<serde_json::Value>(&s).ok().and_then(|v| serde_json::to_string_pretty(&v).ok()) } else { None };
    for l in nice.as_deref().unwrap_or(&s).split('\n') { if l.trim().is_empty() { b.end(0) } else { b.push(l.trim_end()); b.push("\n") } } b.end(0)
}
/// The sign that stands between cells cannot stand in one.
fn one_cell(c: &mut String) -> String { std::mem::take(c).trim().replace('\n', " ").replace('|', "¦") }
/// A table as text: the sign between the cells is the one the first lines agree on.
pub fn table(s: &str, tab: bool, b: &mut Builder) {
    let head: Vec<&str> = s.lines().take(20).collect(); let sep = if tab { '\t' } else { [',', ';', '\t', '|'].into_iter().max_by_key(|c| { let n: Vec<usize> = head.iter().map(|l| l.matches(*c).count()).collect(); let f = n.first().copied().unwrap_or(0); f * n.iter().filter(|x| **x == f).count() }).unwrap() };
    let (mut cell, mut row, mut q) = (String::new(), Vec::<String>::new(), false); let mut cs = s.chars().peekable();
    let flush = |cell: &mut String, row: &mut Vec<String>, b: &mut Builder| { row.push(one_cell(cell)); if row.iter().any(|c| !c.is_empty()) { b.row(); b.push(&row.join(" | ")) } row.clear() };
    while let Some(c) = cs.next() { if b.full() { break } match c { '"' if q => if cs.peek() == Some(&'"') { cell.push('"'); cs.next(); } else { q = false }, '"' if cell.trim().is_empty() => { q = true; cell.clear() } '\r' if !q => {} '\n' if !q => flush(&mut cell, &mut row, b), c if c == sep && !q => row.push(one_cell(&mut cell)), c => cell.push(c) } }
    if !cell.is_empty() || !row.is_empty() { flush(&mut cell, &mut row, b) } b.end(0)
}
/// What WordPad and old mail programs write.
pub fn rtf(v: &[u8], b: &mut Builder) {
    let (mut p, mut off, mut deep, mut uc, mut left) = (0, None::<usize>, 0usize, 1usize, 0usize); let mut cells = false; const ASIDE: [&str; 22] = ["fonttbl", "colortbl", "stylesheet", "info", "pict", "object", "header", "footer", "headerl", "headerr", "headerf", "footerl", "footerr", "footerf", "listtable", "listoverridetable", "rsidtbl", "generator", "xmlnstbl", "themedata", "datastore", "fldinst"];
    while p < v.len() {
        let c = v[p]; p += 1; let mut say = |s: &str, left: &mut usize| if *left > 0 { *left -= 1 } else if off.is_none() { b.push(s) };
        match c {
            b'{' => deep += 1, b'}' => { if off == Some(deep) { off = None } deep = deep.saturating_sub(1) } b'\r' | b'\n' => {}
            b'\\' => { let Some(&n) = v.get(p) else { break };
                if n == b'\'' { let h = v.get(p + 1..p + 3).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u8::from_str_radix(h, 16).ok()); p += 3; if let Some(h) = h { say(&old(h).to_string(), &mut left) } }
                else if n == b'*' { p += 1; if off.is_none() { off = Some(deep) } } else if !n.is_ascii_alphabetic() { p += 1; match n { b'~' => say(" ", &mut left), b'_' => say("-", &mut left), b'\\' | b'{' | b'}' => say(&(n as char).to_string(), &mut left), _ => {} } }
                else { let s = p; while p < v.len() && v[p].is_ascii_alphabetic() { p += 1 } let w = std::str::from_utf8(&v[s..p]).unwrap_or(""); let s = p; if v.get(p) == Some(&b'-') { p += 1 } while p < v.len() && v[p].is_ascii_digit() { p += 1 } let n: Option<i32> = std::str::from_utf8(&v[s..p]).ok().and_then(|x| x.parse().ok()); if v.get(p) == Some(&b' ') { p += 1 }
                    if ASIDE.contains(&w) { if off.is_none() { off = Some(deep) } continue } if off.is_some() { if w == "bin" { p = p.saturating_add(n.unwrap_or(0).max(0) as usize) } continue }
                    match w { "par" | "sect" => if cells { b.push(" ") } else { let h = titled(b.current().trim(), false); b.end(if h { 3 } else { 0 }) }, "page" => { b.end(0); b.unit = Unit::Page; b.turn() } "line" => b.push("\n"), "tab" => b.push(" "), "cell" => b.push(" | "), "trowd" => { if !cells { b.row() } cells = true } "row" => { b.row(); cells = false }
                        "uc" => uc = n.unwrap_or(1).max(0) as usize, "u" => { let c = n.unwrap_or(0); let c = if c < 0 { c + 65536 } else { c }; b.push(&char::from_u32(c as u32).unwrap_or('\u{FFFD}').to_string()); left = uc } "emdash" => b.push("—"), "endash" => b.push("–"), "lquote" => b.push("‘"), "rquote" => b.push("’"), "ldblquote" => b.push("“"), "rdblquote" => b.push("”"), "bullet" => b.push("•"), "bin" => p = p.saturating_add(n.unwrap_or(0).max(0) as usize), _ => {} } } }
            c => say(&old(c).to_string(), &mut left)
        }
    }
    b.end(0)
}
