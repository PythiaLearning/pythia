//! What is between tags: enough of XML and of HTML for the documents people have, and never a complaint about them.
use crate::Builder;

pub enum Tok<'a> { /** its name in lower case without its prefix, its attributes, and whether it closes at once */ Open(String, &'a str, bool), Close(String), Text(&'a str) }
pub struct Tags<'a> { s: &'a str, p: usize }
impl<'a> Tags<'a> {
    pub fn new(s: &'a str) -> Tags<'a> { Tags { s, p: 0 } }
    /// Go to the end of what was just opened, without looking inside: a script, a style.
    pub fn past(&mut self, name: &str) {
        let mut p = self.p; while let Some(i) = self.s[p..].find("</") { p += i + 2; let t = self.s[p..].split(['>', ' ']).next().unwrap_or(""); if t.rsplit(':').next().unwrap_or("").eq_ignore_ascii_case(name) { self.p = p - 2; return } } self.p = self.s.len()
    }
}
impl<'a> Iterator for Tags<'a> {
    type Item = Tok<'a>;
    fn next(&mut self) -> Option<Tok<'a>> {
        loop {
            let r = &self.s[self.p..]; if r.is_empty() { return None }
            if !r.starts_with('<') || !r[1..].starts_with(|c: char| c.is_ascii_alphabetic() || matches!(c, '/' | '!' | '?')) { let one = r.chars().next().map_or(0, |c| c.len_utf8()); let n = r[one..].find('<').map_or(r.len(), |i| i + one); self.p += n; return Some(Tok::Text(&r[..n])) }
            if let Some(c) = r.strip_prefix("<!--") { self.p += c.find("-->").map_or(r.len(), |i| i + 7); continue }
            if let Some(c) = r.strip_prefix("<![CDATA[") { let n = c.find("]]>"); self.p += n.map_or(r.len(), |i| i + 12); return Some(Tok::Text(&c[..n.unwrap_or(c.len())])) }
            // the end of the tag, not a ">" inside an attribute
            let (mut q, mut n) = (0u8, r.len()); for (i, c) in r.bytes().enumerate().skip(1).take(100_000) { if q != 0 { if c == q { q = 0 } } else if c == b'"' || c == b'\'' { q = c } else if c == b'>' { n = i + 1; break } } if q != 0 { n = r.find('>').map_or(r.len(), |i| i + 1) }
            self.p += n; let t = r[1..n].trim_end_matches('>'); if t.starts_with(['!', '?']) { continue } let name = |t: &str| t.split(|c: char| c.is_whitespace() || c == '/').next().unwrap_or("").rsplit(':').next().unwrap_or("").to_ascii_lowercase();
            return Some(if let Some(c) = t.strip_prefix('/') { Tok::Close(name(c)) } else { let e = t.find(|c: char| c.is_whitespace() || c == '/').unwrap_or(t.len()); Tok::Open(name(t), &t[e..], t.ends_with('/')) })
        }
    }
}
/// One attribute, whatever its prefix.
pub fn attr(a: &str, name: &str) -> Option<String> {
    let mut p = 0; while let Some(i) = a[p..].find(name) { let s = p + i; let e = s + name.len(); p = e; if s > 0 && !a[..s].ends_with([' ', ':', '\n', '\t', '\r', '"', '\'']) { continue } let r = a[e..].trim_start(); let Some(r) = r.strip_prefix('=') else { continue }; let r = r.trim_start(); return Some(plain(match r.chars().next() { Some(q @ ('"' | '\'')) => r[1..].split(q).next().unwrap_or(""), _ => r.split(|c: char| c.is_whitespace() || c == '/').next().unwrap_or("") })) } None
}
/// "&eacute;", "&#233;", "&amp;" as what they stand for.
pub fn plain(s: &str) -> String {
    if !s.contains('&') { return s.into() } let mut o = String::with_capacity(s.len()); let mut r = s;
    while let Some(i) = r.find('&') {
        o += &r[..i]; r = &r[i..]; let e = r.bytes().take(12).position(|c| c == b';'); let c = e.and_then(|e| { let n = &r[1..e]; if let Some(d) = n.strip_prefix('#') { let v = if let Some(h) = d.strip_prefix(['x', 'X']) { u32::from_str_radix(h, 16).ok()? } else { d.parse().ok()? }; return char::from_u32(v).map(|c| c.to_string()) }
            Some(match n { "amp" => "&", "lt" => "<", "gt" => ">", "quot" => "\"", "apos" => "'", "nbsp" => " ", "rsquo" => "’", "lsquo" => "‘", "ldquo" => "“", "rdquo" => "”", "laquo" => "«", "raquo" => "»", "ndash" => "–", "mdash" => "—", "hellip" => "…", "bull" => "•", "middot" => "·", "euro" => "€", "pound" => "£", "yen" => "¥", "copy" => "©", "reg" => "®", "trade" => "™", "deg" => "°", "times" => "×", "szlig" => "ß", "aelig" => "æ", "AElig" => "Æ", "oelig" => "œ", "OElig" => "Œ", "oslash" => "ø", "Oslash" => "Ø", "iquest" => "¿", "iexcl" => "¡", "sect" => "§", "para" => "¶", "ordm" => "º", "ordf" => "ª", "shy" | "zwnj" | "zwj" => "", "ensp" | "emsp" | "thinsp" => " ", "frac12" => "½", "sup2" => "²", "rarr" => "→", "larr" => "←", "minus" => "−", "le" => "≤", "ge" => "≥", _ => { return accented(n) } }.to_string()) });
        match (c, e) { (Some(c), Some(e)) => { o += &c; r = &r[e + 1..] } _ => { o.push('&'); r = &r[1..] } }
    }
    o + r
}
/// "eacute": the same names as in the fonts, a letter then its accent.
fn accented(n: &str) -> Option<String> { let n = n.replace("uml", "dieresis").replace("circ", "circumflex").replace("cedil", "cedilla"); crate::font::glyph(&n).filter(|_| n.len() > 4 && n.is_ascii()) }

/// A page of the web, or a chapter of a book: titles, paragraphs, lists, tables.
pub fn html(s: &str, b: &mut Builder) {
    let mut t = Tags::new(s); let mut head = 0; let mut pre = 0; let mut cell = false; let mut off: Vec<String> = vec![]; const ASIDE: [&str; 5] = ["nav", "footer", "aside", "button", "select"];
    while let Some(k) = t.next() {
        match k {
            Tok::Open(n, _, closed) => {
                if matches!(&*n, "script" | "style" | "noscript" | "template" | "svg" | "math" | "iframe" | "object") && !closed { t.past(&n); continue } if ASIDE.contains(&&*n) && !closed || !off.is_empty() && off.last() == Some(&n) { if off.len() < 1000 { off.push(n) } continue } if !off.is_empty() { continue }
                match &*n {
                    "title" => { t.past("title") } "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => { b.end(0); head = n.as_bytes()[1] - b'0' } "br" => b.push(if pre > 0 || head == 0 { "\n" } else { " " }), "pre" => { b.end(0); pre += 1 }
                    "li" => { b.end(0); b.push("• ") } "td" | "th" => { if cell { b.push(" | ") } cell = true } "tr" => { b.row(); cell = false } "img" => {}
                    "p" | "div" if cell => b.push(" "), "p" | "div" | "section" | "article" | "ul" | "ol" | "dl" | "dt" | "dd" | "table" | "blockquote" | "hr" | "header" | "main" | "figure" | "figcaption" | "body" | "form" => { b.end(head); if n != "table" { cell = false } }
                    _ => {}
                }
            }
            Tok::Close(n) => {
                if let Some(o) = off.last() { if *o == n { off.pop(); } continue }
                match &*n { "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => { b.end(head); head = 0 } "pre" => { b.end(0); pre = (pre - 1i32).max(0) } "table" => { b.end(0); cell = false } "p" | "div" if cell => b.push(" "), "p" | "div" | "li" | "section" | "article" | "blockquote" | "figcaption" | "dt" | "dd" | "body" => b.end(head), _ => {} }
            }
            Tok::Text(x) => if off.is_empty() { let x = plain(x); if pre > 0 { b.push(&x) } else { b.words(&x) } }
        }
    }
    b.end(0)
}
