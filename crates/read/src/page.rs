//! What a page of a .pdf draws, reduced to its letters and where each one stands.
use crate::{font::Font, pdf::{Dict, File, Lex, Obj}};
use std::{cell::RefCell, collections::HashMap, rc::Rc};

type M = [f32; 6];
const ONE: M = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
fn mul(a: M, b: M) -> M { [a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3], a[4] * b[0] + a[5] * b[2] + b[4], a[4] * b[1] + a[5] * b[3] + b[5]] }

/// One letter: where it starts and ends along its own line, how high, how large, and which way it runs in degrees.
#[derive(Clone, Debug)] pub struct Letter { pub t: Rc<str>, pub x: f32, pub y: f32, pub e: f32, pub size: f32, pub turn: i16, pub bold: bool, /** its place in the order of drawing */ pub seq: u32, /** a piece of a line that stands apart, and may be a cell */ pub apart: bool }
#[derive(Default)] pub struct Drawn { pub letters: Vec<Letter>, pub pictures: usize }
/// More letters than any page has.
const MOST: usize = 300_000;

#[derive(Clone)] struct State { ctm: M, font: Option<Rc<Font>>, size: f32, tc: f32, tw: f32, tz: f32, tl: f32, rise: f32 }
/// The fonts already read, by the number of their object.
#[derive(Default)] pub struct Fonts(RefCell<HashMap<u32, Rc<Font>>>);
impl Fonts {
    fn get(&self, f: &File, res: &Dict, name: &str) -> Option<Rc<Font>> {
        let all = f.key(res, "Font"); let r = all.dict()?.get(name)?; self.load(f, r)
    }
    fn load(&self, f: &File, r: &Obj) -> Option<Rc<Font>> {
        if let Obj::Ref(n) = r { if let Some(x) = self.0.borrow().get(n) { return Some(x.clone()) } } let o = f.get(r); let x = Rc::new(Font::load(f, o.dict()?)); if let Obj::Ref(n) = r { self.0.borrow_mut().insert(*n, x.clone()); } Some(x)
    }
}

pub fn draw(f: &File, fonts: &Fonts, page: &Dict) -> Drawn {
    let mut out = Drawn::default(); let mut b = vec![];
    match f.key(page, "Contents") { Obj::Stream(s) => b = f.data(&s), Obj::Arr(a) => for o in a.iter() { if let Obj::Stream(s) = f.get(o) { b.extend(f.data(&s)); b.push(b'\n') } if f.clock.over() { break } }, _ => {} }
    let res = f.key(page, "Resources"); let none = Dict::new(); let s = State { ctm: ONE, font: None, size: 1.0, tc: 0.0, tw: 0.0, tz: 1.0, tl: 0.0, rise: 0.0 };
    run(f, fonts, &b, res.dict().unwrap_or(&none), s.clone(), 0, &mut out);
    // what somebody filled in a form, and the notes written over the page
    for a in f.key(page, "Annots").arr().iter().take(5000) {
        if f.clock.over() { break } let a = f.get(a); let Some(a) = a.dict() else { continue }; if !matches!(f.key(a, "Subtype").name(), Some("Widget" | "FreeText" | "Stamp")) || f.key(a, "F").num().unwrap_or(0.0) as u32 & 2 != 0 { continue }
        let four = |o: Obj| <[f32; 4]>::try_from(o.arr().iter().map(|o| f.get(o).num().unwrap_or(0.0) as f32).collect::<Vec<_>>()).ok().map(|r| [r[0].min(r[2]), r[1].min(r[3]), r[0].max(r[2]), r[1].max(r[3])]); let Some(r) = four(f.key(a, "Rect")) else { continue };
        let ap = f.key(a, "AP"); let mut n = ap.dict().map_or(Obj::Nil, |d| f.key(d, "N")); if let Obj::Dict(d) = &n { n = match f.key(a, "AS").name() { Some(k) => f.key(d, k), None => Obj::Nil } } let before = out.letters.len();
        if let Obj::Stream(x) = &n {
            let m = f.key(&x.d, "Matrix"); let m = M::try_from(m.arr().iter().map(|o| f.get(o).num().unwrap_or(0.0) as f32).collect::<Vec<_>>()).unwrap_or(ONE); let b = four(f.key(&x.d, "BBox")).unwrap_or([0.0, 0.0, r[2] - r[0], r[3] - r[1]]);
            let c: Vec<M> = [(0, 1), (2, 1), (0, 3), (2, 3)].iter().map(|(i, j)| mul([1.0, 0.0, 0.0, 1.0, b[*i], b[*j]], m)).collect(); let min = |k: usize| c.iter().map(|c| c[k]).fold(f32::MAX, f32::min); let max = |k: usize| c.iter().map(|c| c[k]).fold(f32::MIN, f32::max); let (w, h) = (max(4) - min(4), max(5) - min(5)); let (sx, sy) = (if w > 0.0 { (r[2] - r[0]) / w } else { 1.0 }, if h > 0.0 { (r[3] - r[1]) / h } else { 1.0 });
            let mut t = s.clone(); t.ctm = mul(m, [sx, 0.0, 0.0, sy, r[0] - min(4) * sx, r[1] - min(5) * sy]); let res = f.key(&x.d, "Resources"); run(f, fonts, &f.data(x), res.dict().unwrap_or(&none), t, 1, &mut out)
        }
        if out.letters.len() == before && !matches!(f.key(a, "FT").name(), Some("Btn" | "Sig")) { let v = ["V", "Contents"].iter().find_map(|k| if let Obj::Str(v) = f.key(a, k) { Some(words(&v)) } else { None }).unwrap_or_default(); let z = (r[3] - r[1]).clamp(4.0, 12.0); let mut x = r[0]; for c in v.chars().take(5000) { let seq = out.letters.len() as u32; out.letters.push(Letter { t: c.to_string().into(), x, y: r[1], e: x + z * 0.5, size: z, turn: 0, bold: false, seq, apart: false }); x += z * 0.5 } }
    }
    out
}
fn run(f: &File, fonts: &Fonts, b: &[u8], res: &Dict, mut s: State, deep: usize, out: &mut Drawn) {
    let mut l = Lex::new(b, 0, false); let mut a: Vec<Obj> = vec![]; let mut kept: Vec<State> = vec![]; let (mut tm, mut lm) = (ONE, ONE); let mut steps = 0u32;
    // a piece of text with the words it stands for ("fi" drawn as a picture): the first letter carries them, the others nothing
    let mut marks: Vec<Option<Rc<str>>> = vec![]; let mut said = false;
    while let Some(o) = l.next() {
        let Obj::Op(op) = &o else { if a.len() < 4000 { a.push(o) } continue }; steps += 1; if steps & 1023 == 0 && f.clock.over() || out.letters.len() > MOST { return }
        let n = |i: usize| a.get(i).and_then(|o| o.num()).unwrap_or(0.0) as f32; let six = || [n(0), n(1), n(2), n(3), n(4), n(5)];
        let mut show = |s: &State, tm: &mut M, t: &[u8], out: &mut Drawn| {
            let Some(font) = s.font.clone() else { return }; let given = marks.iter().rev().find_map(|m| m.clone());
            font.each(t, |mut t, w, space| {
                let r = mul([s.size * s.tz, 0.0, 0.0, s.size, 0.0, s.rise], mul(*tm, s.ctm)); let w = if font.down { 1.0 } else { w }; let across = w * s.size * s.tz; let next = across + (s.tc + if space { s.tw } else { 0.0 }) * s.tz;
                if let Some(g) = &given { t = if said { "".into() } else { g.clone() }; said = true }
                let r = if font.down { mul([0.0, -1.0, 1.0, 0.0, -0.4, 0.0], r) } else { r }; let (dx, dy) = (r[0], r[1]); let long = (dx * dx + dy * dy).sqrt(); let size = (r[2] * r[2] + r[3] * r[3]).sqrt();
                if !t.is_empty() && size > 0.05 && size < 5000.0 && long > 0.0 && r.iter().all(|x| x.is_finite()) {
                    let (c, d) = (dx / long, dy / long); let turn = dy.atan2(dx).to_degrees().round() as i16; let x = r[4] * c + r[5] * d; let y = r[5] * c - r[4] * d; let seq = out.letters.len() as u32; out.letters.push(Letter { t, x, y, e: x + w * long, size, turn, bold: font.bold, seq, apart: false });
                }
                *tm = mul([1.0, 0.0, 0.0, 1.0, if font.down { 0.0 } else { next }, if font.down { -s.size - s.tc } else { 0.0 }], *tm)
            })
        };
        match &**op {
            "q" => if kept.len() < 500 { kept.push(s.clone()) }, "Q" => if let Some(k) = kept.pop() { s = k },
            "cm" => s.ctm = mul(six(), s.ctm), "BT" => { tm = ONE; lm = ONE } "Tc" => s.tc = n(0), "Tw" => s.tw = n(0), "Tz" => s.tz = n(0) / 100.0, "TL" => s.tl = n(0), "Ts" => s.rise = n(0),
            "Tf" => { if let Some(x) = a.first().and_then(|o| o.name()) { s.font = fonts.get(f, res, x) } s.size = n(1) }
            "gs" => { let g = f.key(res, "ExtGState"); if let Some(g) = a.first().and_then(|o| o.name()).and_then(|x| Some(f.key(g.dict()?, x))) { if let Some(d) = g.dict() { let v = f.key(d, "Font"); if let [r, z] = v.arr() { s.font = fonts.load(f, r); s.size = z.num().unwrap_or(1.0) as f32 } } } }
            "Td" | "TD" => { if &**op == "TD" { s.tl = -n(1) } lm = mul([1.0, 0.0, 0.0, 1.0, n(0), n(1)], lm); tm = lm } "Tm" => { lm = six(); tm = lm } "T*" => { lm = mul([1.0, 0.0, 0.0, 1.0, 0.0, -s.tl], lm); tm = lm }
            "Tj" => if let Some(Obj::Str(t)) = a.first() { show(&s, &mut tm, t, out) },
            "'" | "\"" => { if &**op == "\"" { s.tw = n(0); s.tc = n(1) } lm = mul([1.0, 0.0, 0.0, 1.0, 0.0, -s.tl], lm); tm = lm; if let Some(Obj::Str(t)) = a.last() { show(&s, &mut tm, t, out) } }
            "TJ" => for o in a.first().map_or(&[][..], |o| o.arr()) { match o { Obj::Str(t) => show(&s, &mut tm, t, out), Obj::Num(k) => tm = mul([1.0, 0.0, 0.0, 1.0, -*k as f32 / 1000.0 * s.size * s.tz, 0.0], tm), _ => {} } },
            "BDC" | "BMC" => { let p = match a.get(1) { Some(Obj::Name(x)) => f.key(res, "Properties").dict().map_or(Obj::Nil, |d| f.key(d, x)), Some(o) => o.clone(), None => Obj::Nil }; let t = p.dict().map(|d| f.key(d, "ActualText")).and_then(|t| if let Obj::Str(t) = t { Some(words(&t)) } else { None }); if t.is_some() { said = false } if marks.len() < 1000 { marks.push(t) } }
            "EMC" => { marks.pop(); }
            "BI" => { out.pictures += 1; while let Some(o) = l.next() { if matches!(&o, Obj::Op(x) if &**x == "ID") { break } } // a small picture in the middle of the page: go to its end
                let mut p = l.p + 1; while p + 2 < b.len() { if b[p] == b'E' && b[p + 1] == b'I' && b[p - 1].is_ascii_whitespace() && b[p + 2].is_ascii_whitespace() && b[p + 2..b.len().min(p + 12)].iter().all(|c| matches!(c, 9 | 10 | 13 | 32..=126)) { break } p += 1 } l.p = (p + 2).min(b.len()) }
            "Do" => { let x = f.key(res, "XObject"); if let Some(Obj::Stream(x)) = a.first().and_then(|o| o.name()).and_then(|n| Some(f.key(x.dict()?, n))) { match f.key(&x.d, "Subtype").name() { Some("Image") => out.pictures += 1, Some("Form") if deep < 12 => {
                let m = f.key(&x.d, "Matrix"); let m: Vec<f32> = m.arr().iter().map(|o| f.get(o).num().unwrap_or(0.0) as f32).collect(); let mut t = s.clone(); if let Ok(m) = <M>::try_from(m) { t.ctm = mul(m, s.ctm) } let r = f.key(&x.d, "Resources"); run(f, fonts, &f.data(&x), r.dict().unwrap_or(res), t, deep + 1, out) } _ => {} } } }
            _ => {}
        }
        a.clear();
    }
}
/// A text of the file itself, not of a page: a title, a note.
pub fn words(s: &[u8]) -> Rc<str> {
    let t: String = if s.starts_with(&[0xfe, 0xff]) { let u: Vec<u16> = s[2..].chunks_exact(2).map(|c| (c[0] as u16) << 8 | c[1] as u16).collect(); String::from_utf16_lossy(&u) } else if s.starts_with(&[0xef, 0xbb, 0xbf]) { String::from_utf8_lossy(&s[3..]).into() } else { crate::text::cp1252(s) };
    t.chars().filter(|c| !c.is_control()).collect::<String>().into()
}
