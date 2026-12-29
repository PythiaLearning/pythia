//! The file of a .pdf: its objects, where they are, and what they are packed with. The table that says where things
//! are is often wrong, so whatever is not where it should be is looked for in the whole file.
//! Anybody can make a .pdf that points to itself or unpacks into terabytes: everything here is counted.
use crate::{crypt::Lock, Clock};
use std::{cell::{Cell, RefCell}, collections::{HashMap, HashSet}, rc::Rc};

pub type Dict = HashMap<Rc<str>, Obj>;
#[derive(Clone, Debug)]
pub enum Obj { Nil, Bool(bool), Num(f64), Str(Rc<[u8]>), Name(Rc<str>), Arr(Rc<Vec<Obj>>), Dict(Rc<Dict>), Stream(Rc<Stream>), Ref(u32), /** anything else: an operator in a page, `obj`, `endobj` in the file */ Op(Rc<str>) }
#[derive(Debug)]
pub struct Stream { pub d: Dict, from: usize, to: usize, id: (u32, u16) }
impl Obj {
    pub fn num(&self) -> Option<f64> { if let Obj::Num(n) = self { Some(*n) } else { None } }
    pub fn name(&self) -> Option<&str> { if let Obj::Name(n) = self { Some(n) } else { None } }
    pub fn arr(&self) -> &[Obj] { if let Obj::Arr(a) = self { a } else { &[] } }
    /// The dictionary, or the one in front of a stream.
    pub fn dict(&self) -> Option<&Dict> { match self { Obj::Dict(d) => Some(d), Obj::Stream(s) => Some(&s.d), _ => None } }
    fn is(&self, op: &str) -> bool { matches!(self, Obj::Op(o) if &**o == op) }
}

// ---------- words of the file ----------
pub struct Lex<'a> { pub b: &'a [u8], pub p: usize, /** "12 0 R" points to an object: in the file, never in a page */ pub refs: bool }
const DEEP: usize = 60;
/// More objects than any file has.
const MANY: usize = 1_000_000;
fn space(c: u8) -> bool { matches!(c, 0 | 9 | 10 | 12 | 13 | 32) }
fn edge(c: u8) -> bool { space(c) || matches!(c, b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%') }
fn hex(c: u8) -> Option<u8> { (c as char).to_digit(16).map(|x| x as u8) }
impl<'a> Lex<'a> {
    pub fn new(b: &'a [u8], p: usize, refs: bool) -> Lex<'a> { Lex { b, p, refs } }
    fn at(&self, i: usize) -> u8 { self.b.get(self.p + i).copied().unwrap_or(0) }
    fn blank(&mut self) {
        while self.p < self.b.len() { let c = self.b[self.p]; if space(c) { self.p += 1 } else if c == b'%' { while self.p < self.b.len() && !matches!(self.b[self.p], 10 | 13) { self.p += 1 } } else { break } }
    }
    pub fn next(&mut self) -> Option<Obj> { self.obj(0) }
    fn obj(&mut self, deep: usize) -> Option<Obj> {
        self.blank(); if self.p >= self.b.len() { return None }
        Some(match self.b[self.p] {
            b'/' => { self.p += 1; Obj::Name(self.name()) }
            b'(' => { self.p += 1; Obj::Str(self.string().into()) }
            b'<' if self.at(1) == b'<' => { self.p += 2; Obj::Dict(self.dict(deep).into()) }
            b'<' => { self.p += 1; let mut o = vec![]; let mut half = None; while self.p < self.b.len() { let c = self.b[self.p]; self.p += 1; if c == b'>' { break } if let Some(h) = hex(c) { match half.take() { None => half = Some(h), Some(a) => o.push(a << 4 | h) } } } if let Some(a) = half { o.push(a << 4) } Obj::Str(o.into()) }
            b'[' => { self.p += 1; let mut v = vec![]; if deep < DEEP { while let Some(o) = self.obj(deep + 1) { if o.is("]") || o.is("endobj") || o.is("ET") { break } v.push(o) } } Obj::Arr(v.into()) }
            b'>' if self.at(1) == b'>' => { self.p += 2; Obj::Op(">>".into()) }
            c @ (b']' | b')' | b'>' | b'{' | b'}') => { self.p += 1; Obj::Op((c as char).to_string().into()) }
            b'0'..=b'9' | b'+' | b'-' | b'.' => self.number(),
            _ => { let s = self.p; while self.p < self.b.len() && !edge(self.b[self.p]) { self.p += 1 } match &self.b[s..self.p] { b"true" => Obj::Bool(true), b"false" => Obj::Bool(false), b"null" => Obj::Nil, w => Obj::Op(String::from_utf8_lossy(&w[..w.len().min(40)]).into()) } }
        })
    }
    fn name(&mut self) -> Rc<str> {
        let mut o = String::new();
        while self.p < self.b.len() && !edge(self.b[self.p]) {
            let mut c = self.b[self.p]; self.p += 1;
            if c == b'#' { if let (Some(a), Some(b)) = (hex(self.at(0)), hex(self.at(1))) { c = a << 4 | b; self.p += 2 } } o.push(c as char);
        }
        o.into()
    }
    fn string(&mut self) -> Vec<u8> {
        let (mut o, mut open) = (vec![], 1);
        while self.p < self.b.len() {
            let c = self.b[self.p]; self.p += 1;
            match c {
                b'(' => { open += 1; o.push(c) } b')' => { open -= 1; if open == 0 { break } o.push(c) }
                b'\\' => { let e = self.at(0); self.p += 1; match e { b'n' => o.push(10), b'r' => o.push(13), b't' => o.push(9), b'b' => o.push(8), b'f' => o.push(12), 13 => if self.at(0) == 10 { self.p += 1 }, 10 => {}
                    b'0'..=b'7' => { let mut v = (e - b'0') as u32; for _ in 0..2 { let d = self.at(0); if !(b'0'..=b'7').contains(&d) { break } v = v * 8 + (d - b'0') as u32; self.p += 1 } o.push(v as u8) } _ => o.push(e) } }
                _ => o.push(c),
            }
        }
        o
    }
    fn digits(&self, mut p: usize) -> Option<(u32, usize)> { let s = p; let mut v = 0u64; while p < self.b.len() && self.b[p].is_ascii_digit() && p - s < 11 { v = v * 10 + (self.b[p] - b'0') as u64; p += 1 } (p > s && v <= u32::MAX as u64).then_some((v as u32, p)) }
    fn number(&mut self) -> Obj {
        if self.refs { if let Some((n, p)) = self.digits(self.p) { if p < self.b.len() && space(self.b[p]) { // 12 0 R
            let skip = |mut p: usize| { while p < self.b.len() && space(self.b[p]) { p += 1 } p };
            if let Some((_, q)) = self.digits(skip(p)) { let r = skip(q); if q < r && self.b.get(r) == Some(&b'R') && self.b.get(r + 1).map_or(true, |c| edge(*c)) { self.p = r + 1; return Obj::Ref(n) } }
        } } }
        let (mut neg, mut v, mut dot, mut any) = (false, 0f64, 0f64, false); let s = self.p;
        while self.p < self.b.len() { let c = self.b[self.p]; match c { b'-' if !any => neg = true, b'+' if !any => {} b'-' => { while self.p < self.b.len() && !edge(self.b[self.p]) { self.p += 1 } break } b'.' if dot == 0.0 => { dot = 1.0; any = true } b'0'..=b'9' => { any = true; if dot > 0.0 { dot /= 10.0; v += dot * (c - b'0') as f64 } else { v = v * 10.0 + (c - b'0') as f64 } } _ => break } self.p += 1 }
        if self.p < self.b.len() && !edge(self.b[self.p]) && !any { while self.p < self.b.len() && !edge(self.b[self.p]) { self.p += 1 } return Obj::Op(String::from_utf8_lossy(&self.b[s..self.p.min(s + 40)]).into()) }
        if self.p == s { self.p += 1 } Obj::Num(if neg { -v } else { v })
    }
    fn dict(&mut self, deep: usize) -> Dict {
        let mut d = Dict::new(); if deep >= DEEP { return d }
        while let Some(k) = self.obj(deep + 1) {
            match k { Obj::Name(k) => { let was = self.p; match self.obj(deep + 1) { Some(v) if v.is(">>") => { d.insert(k, Obj::Nil); break } Some(v) if v.is("endobj") || v.is("stream") => { self.p = was; break } Some(v) => { d.insert(k, v); } None => break } } o if o.is(">>") || o.is("endobj") || o.is("stream") => { if !o.is(">>") { self.p -= 6 } break } _ => {} }
        }
        d
    }
}

// ---------- where things are ----------
#[derive(Clone, Copy, Debug)] enum Loc { At(usize), In(u32, usize) }
/// What an object that holds others unpacks to, and for each of them its number, where it starts and where the next one does.
type Packed = Rc<(Vec<u8>, Vec<(u32, usize, usize)>)>;
pub struct File<'a> {
    b: &'a [u8], at: RefCell<HashMap<u32, Loc>>, have: RefCell<HashMap<u32, Obj>>, packs: RefCell<HashMap<u32, Packed>>, open: RefCell<HashSet<u32>>, lock: RefCell<Option<Lock>>,
    trailer: RefCell<Dict>, scanned: Cell<bool>, pub clock: &'a Clock,
}
fn find(b: &[u8], w: &[u8], from: usize) -> Option<usize> { if from >= b.len() { return None } b[from..].windows(w.len()).position(|x| x == w).map(|i| i + from) }
/// Why a file cannot be opened.
pub enum Shut { Locked, Broken }

impl<'a> File<'a> {
    pub fn open(b: &'a [u8], clock: &'a Clock) -> Result<File<'a>, Shut> {
        let head = b[..b.len().min(4096)].windows(5).position(|w| w == b"%PDF-").unwrap_or(0); let b = &b[head..];
        let f = File { b, at: Default::default(), have: Default::default(), packs: Default::default(), open: Default::default(), lock: Default::default(), trailer: Default::default(), scanned: Cell::new(false), clock };
        f.table(); f.unlock()?; if f.pages_root().is_none() { f.scan()?; if f.pages_root().is_none() && f.of_type("Page").is_empty() { return Err(Shut::Broken) } } Ok(f)
    }
    fn trail(&self, k: &str) -> Obj { let o = self.trailer.borrow().get(k).cloned().unwrap_or(Obj::Nil); self.get(&o) }
    fn pages_root(&self) -> Option<Obj> { let p = self.key(self.trail("Root").dict()?, "Pages"); p.dict().filter(|d| d.contains_key("Kids"))?; Some(p) }
    /// It opens for anybody, or it needs a password we do not have.
    fn unlock(&self) -> Result<(), Shut> {
        let e = self.trail("Encrypt"); let Some(d) = e.dict() else { return Ok(()) }; let id = self.trail("ID"); let id = id.arr().first().map(|o| self.get(o)); let id: Rc<[u8]> = if let Some(Obj::Str(s)) = id { s } else { Rc::new([]) };
        let whole: Dict = d.iter().map(|(k, v)| (k.clone(), self.get(v))).collect(); *self.lock.borrow_mut() = Some(Lock::open(&whole, &id, |o| self.get(o)).ok_or(Shut::Locked)?); self.have.borrow_mut().clear(); self.packs.borrow_mut().clear(); Ok(())
    }
    fn table(&self) {
        let tail = self.b.len().saturating_sub(2048); let Some(s) = self.b[tail..].windows(9).rposition(|w| w == b"startxref") else { return };
        let mut todo: Vec<usize> = vec![]; if let Some(Obj::Num(n)) = Lex::new(self.b, tail + s + 9, false).next() { todo.push(n as usize) } let mut seen = HashSet::new();
        while let Some(p) = todo.pop() {
            if p >= self.b.len() || !seen.insert(p) || seen.len() > 1000 { continue } let mut l = Lex::new(self.b, p, true);
            let d = match l.next() {
                Some(o) if o.is("xref") => loop {
                    match l.next() {
                        Some(Obj::Num(start)) => { let Some(Obj::Num(n)) = l.next() else { break None }; let (start, n) = (start as u32, n as usize);
                            for i in 0..n { let (Some(Obj::Num(o)), Some(_), Some(k)) = (l.next(), l.next(), l.next()) else { break }; if k.is("n") && o > 0.0 { self.at.borrow_mut().entry(start.saturating_add(i as u32)).or_insert(Loc::At(o as usize)); } else if !k.is("f") && !k.is("n") { break } } }
                        Some(o) if o.is("trailer") => break l.next().and_then(|d| d.dict().cloned()), _ => break None,
                    }
                },
                Some(Obj::Num(_)) => { let o = self.load(p, None); if let Some(Obj::Stream(s)) = &o { self.table_stream(s) } o.and_then(|o| o.dict().cloned()) }
                _ => None,
            };
            let Some(d) = d else { continue }; if let Some(n) = d.get("Prev").and_then(|o| o.num()) { todo.push(n as usize) } if let Some(n) = d.get("XRefStm").and_then(|o| o.num()) { todo.push(n as usize) }
            let mut t = self.trailer.borrow_mut(); for (k, v) in d { t.entry(k).or_insert(v); }
        }
    }
    fn table_stream(&self, s: &Rc<Stream>) {
        let data = self.unpack(s, false); let w: Vec<usize> = s.d.get("W").map_or(&[][..], |o| o.arr()).iter().map(|o| o.num().unwrap_or(0.0) as usize).collect(); if w.len() < 3 || w.iter().any(|x| *x > 8) { return }
        let size = s.d.get("Size").and_then(|o| o.num()).unwrap_or(0.0); let index: Vec<f64> = match s.d.get("Index") { Some(o) => o.arr().iter().filter_map(|o| o.num()).collect(), None => vec![0.0, size] };
        let mut rows = data.chunks_exact((w[0] + w[1] + w[2]).max(1)); let mut at = self.at.borrow_mut();
        for r in index.chunks_exact(2) { for i in 0..r[1] as usize { if at.len() > MANY { return }
            let Some(e) = rows.next() else { return }; let n = |a: usize, b: usize| e[a..a + b].iter().fold(0u64, |v, c| v << 8 | *c as u64); let k = if w[0] == 0 { 1 } else { n(0, w[0]) }; let (x, y) = (n(w[0], w[1]) as usize, n(w[0] + w[1], w[2]) as usize);
            match k { 1 => { at.entry(r[0] as u32 + i as u32).or_insert(Loc::At(x)); } 2 => { at.entry(r[0] as u32 + i as u32).or_insert(Loc::In(x as u32, y)); } _ => {} }
        } }
    }
    /// The table is wrong or missing: go through the file and note every "12 0 obj". The last one of a number is the one.
    fn scan(&self) -> Result<(), Shut> {
        if self.scanned.replace(true) { return Ok(()) } let b = self.b; let mut at = HashMap::new(); let mut packs = vec![]; let mut p = 0; let mut trailers = vec![];
        while let Some(i) = b[p..].iter().position(|c| *c == b'o' || *c == b't') {
            let i = p + i; p = i + 1;
            if b[i..].starts_with(b"obj") && i > 3 {
                let mut q = i; while q > 0 && space(b[q - 1]) { q -= 1 } let e = q; while q > 0 && b[q - 1].is_ascii_digit() { q -= 1 } if q == e || q == 0 || !space(b[q - 1]) { continue } while q > 0 && space(b[q - 1]) { q -= 1 } let e = q; while q > 0 && b[q - 1].is_ascii_digit() { q -= 1 } if q == e { continue }
                if let Some((n, _)) = Lex::new(b, q, false).digits(q) { at.insert(n, Loc::At(q)); let near = &b[i..b.len().min(i + 400)]; if near.windows(7).any(|w| w == b"/ObjStm") { packs.push((n, q)) } else if near.windows(5).any(|w| w == b"/XRef") { trailers.push(q) } }
            } else if b[i..].starts_with(b"trailer") { trailers.push(i) }
        }
        *self.at.borrow_mut() = at; self.have.borrow_mut().clear(); self.packs.borrow_mut().clear();
        for q in trailers { let d = if b[q] == b't' { Lex::new(b, q + 7, true).next() } else { self.load(q, None) }; if let Some(d) = d.as_ref().and_then(|d| d.dict()) { let mut t = self.trailer.borrow_mut(); for (k, v) in d { if !matches!(v, Obj::Nil) { t.insert(k.clone(), v.clone()); } } } }
        if self.lock.borrow().is_none() { self.unlock()? }
        for (n, q) in packs { if self.clock.over() { break } if !matches!(self.at.borrow().get(&n), Some(Loc::At(x)) if *x == q) { continue } if let Some(k) = self.pack(n) { let mut at = self.at.borrow_mut(); for (i, (m, ..)) in k.1.iter().enumerate() { at.entry(*m).or_insert(Loc::In(n, i)); } } }
        if self.trail("Root").dict().is_none() { if let Some(r) = self.of_type("Catalog").pop() { self.trailer.borrow_mut().insert("Root".into(), r); } } Ok(())
    }
    /// Every object of one type, for a file whose tree is broken.
    pub fn of_type(&self, t: &str) -> Vec<Obj> {
        let mut n: Vec<u32> = self.at.borrow().keys().copied().collect(); n.sort_unstable(); n.truncate(200_000);
        n.into_iter().filter(|_| !self.clock.over()).map(|n| self.get(&Obj::Ref(n))).filter(|o| o.dict().and_then(|d| d.get("Type")).and_then(|o| o.name()) == Some(t)).collect()
    }

    // ---------- objects ----------
    /// The object that starts at `p`: "12 0 obj ...". With `want`, only if it has that number.
    fn load(&self, p: usize, want: Option<u32>) -> Option<Obj> {
        let mut l = Lex::new(self.b, p, false); let (n, g) = (l.next()?.num()? as u32, l.next()?.num()? as u16); if !l.next()?.is("obj") || want.map_or(false, |w| w != n) { return None } l.refs = true;
        let o = l.next()?; let Obj::Dict(d) = &o else { return Some(self.plain(o, (n, g))) }; if !l.next().map_or(false, |o| o.is("stream")) { return Some(self.plain(o, (n, g))) }
        let b = self.b; let mut s = l.p; if b.get(s) == Some(&13) { s += 1 } if b.get(s) == Some(&10) { s += 1 } let mut len = d.get("Length").cloned().unwrap_or(Obj::Nil); if matches!(len, Obj::Ref(..)) { len = self.get(&len) }
        let mut e = len.num().map(|n| s.saturating_add(n as usize)).filter(|e| *e <= b.len() && { let mut l = Lex::new(b, *e, false); l.next().map_or(false, |o| o.is("endstream") || o.is("endobj")) });
        if e.is_none() { e = find(b, b"endstream", s).or_else(|| find(b, b"endobj", s)) } let e = e.unwrap_or(b.len());
        let d = match self.plain(o, (n, g)) { Obj::Dict(d) => (*d).clone(), _ => Dict::new() }; Some(Obj::Stream(Stream { d, from: s, to: e, id: (n, g) }.into()))
    }
    /// The same object with its texts unlocked.
    fn plain(&self, o: Obj, id: (u32, u16)) -> Obj {
        let lock = self.lock.borrow(); let Some(k) = lock.as_ref() else { return o };
        fn go(o: &Obj, k: &Lock, id: (u32, u16)) -> Obj { match o { Obj::Str(s) => Obj::Str(k.text(s, id).into()), Obj::Arr(a) => Obj::Arr(a.iter().map(|o| go(o, k, id)).collect::<Vec<_>>().into()), Obj::Dict(d) => Obj::Dict(d.iter().map(|(n, o)| (n.clone(), go(o, k, id))).collect::<Dict>().into()), o => o.clone() } }
        go(&o, k, id)
    }
    fn pack(&self, n: u32) -> Option<Packed> {
        if let Some(p) = self.packs.borrow().get(&n) { return Some(p.clone()) } let o = self.get(&Obj::Ref(n)); let Obj::Stream(s) = &o else { return None }; let data = self.data(s);
        let first = self.key(&s.d, "First").num()? as usize; let count = self.key(&s.d, "N").num()? as usize; let mut l = Lex::new(&data, 0, false); let mut v = vec![];
        while v.len() < count && l.p < first { let (Some(Obj::Num(a)), Some(Obj::Num(b))) = (l.next(), l.next()) else { break }; v.push((a as u32, first.saturating_add(b as usize), data.len())) }
        let mut at: Vec<usize> = v.iter().map(|x| x.1).collect(); at.sort_unstable(); at.dedup(); for x in &mut v { if let Some(e) = at.get(at.partition_point(|a| *a <= x.1)) { x.2 = (*e).min(data.len()) } }
        let p: Packed = Rc::new((data, v)); self.packs.borrow_mut().insert(n, p.clone()); Some(p)
    }
    /// What a reference points to, or the object itself.
    pub fn get(&self, o: &Obj) -> Obj {
        let mut o = o.clone();
        for _ in 0..20 {
            let Obj::Ref(n) = o else { return o }; if let Some(h) = self.have.borrow().get(&n) { return h.clone() }
            if !self.open.borrow_mut().insert(n) { return Obj::Nil } let r = self.fetch(n); self.open.borrow_mut().remove(&n);
            if !matches!(r, Obj::Ref(..)) { let mut h = self.have.borrow_mut(); if h.len() > 200_000 { h.clear() } h.insert(n, r.clone()); } o = r;
        }
        Obj::Nil
    }
    fn fetch(&self, n: u32) -> Obj {
        for _ in 0..2 {
            let at = self.at.borrow().get(&n).copied();
            let r = match at { Some(Loc::At(p)) => self.load(p, Some(n)), Some(Loc::In(s, i)) if s != n => self.pack(s).and_then(|k| { let p = k.1.get(i).filter(|x| x.0 == n).or_else(|| k.1.iter().find(|x| x.0 == n))?; Lex::new(k.0.get(..p.2)?, p.1, true).next() }), _ => None };
            if let Some(o) = r { return o } if at.is_none() && self.scanned.get() || self.scan().is_err() { break }
        }
        Obj::Nil
    }
    pub fn key(&self, d: &Dict, k: &str) -> Obj { d.get(k).map_or(Obj::Nil, |o| self.get(o)) }

    // ---------- what is packed ----------
    pub fn data(&self, s: &Stream) -> Vec<u8> { self.unpack(s, true) }
    fn unpack(&self, s: &Stream, locked: bool) -> Vec<u8> {
        let list = |o: Obj| match o { Obj::Arr(a) => a.iter().map(|o| self.get(o)).collect(), Obj::Nil => vec![], o => vec![o] }; let get = |a: &str, b: &str| { let o = self.key(&s.d, a); if matches!(o, Obj::Nil) { self.key(&s.d, b) } else { o } };
        let fs = list(get("Filter", "F")); let ps = list(get("DecodeParms", "DP")); let raw = &self.b[s.from.min(s.to)..s.to];
        let mut v = match self.lock.borrow().as_ref() { Some(k) if locked && !fs.iter().any(|f| f.name() == Some("Crypt")) => k.data(raw, s.id), _ => raw.to_vec() };
        for (i, f) in fs.iter().enumerate().take(8) { let p = ps.get(i).cloned().unwrap_or(Obj::Nil); v = self.filter(f.name().unwrap_or(""), v, &p) } self.clock.spend(v.len()); v
    }
    fn filter(&self, f: &str, v: Vec<u8>, p: &Obj) -> Vec<u8> {
        let n = |k: &str, d: f64| p.dict().map(|d| self.key(d, k)).and_then(|o| o.num()).unwrap_or(d) as usize; let most = self.clock.room();
        match f {
            "FlateDecode" | "Fl" => undo(inflate(&v, most), n("Predictor", 1.0), n("Colors", 1.0), n("BitsPerComponent", 8.0), n("Columns", 1.0)),
            "LZWDecode" | "LZW" => undo(lzw(&v, n("EarlyChange", 1.0) as u32, most), n("Predictor", 1.0), n("Colors", 1.0), n("BitsPerComponent", 8.0), n("Columns", 1.0)),
            "ASCIIHexDecode" | "AHx" => { let h: Vec<u8> = v.iter().take_while(|c| **c != b'>').filter_map(|c| hex(*c)).collect(); h.chunks(2).map(|c| c[0] << 4 | c.get(1).unwrap_or(&0)).collect() }
            "ASCII85Decode" | "A85" => a85(&v),
            "RunLengthDecode" | "RL" => { let (mut o, mut i) = (vec![], 0); while i < v.len() && o.len() < most { let l = v[i] as usize; i += 1; if l < 128 { o.extend(&v[i.min(v.len())..(i + l + 1).min(v.len())]); i += l + 1 } else if l > 128 { if let Some(c) = v.get(i) { o.extend(std::iter::repeat_n(*c, 257 - l)) } i += 1 } else { break } } o }
            "Crypt" | "" => v, _ => vec![], // pictures
        }
    }
    /// The pages in order, each with what it gets from the ones above it.
    pub fn pages(&self, most: usize) -> Vec<Dict> {
        let mut out = vec![]; let mut seen = HashSet::new(); const DOWN: [&str; 4] = ["Resources", "MediaBox", "Rotate", "CropBox"];
        let mut todo: Vec<(Obj, Dict)> = self.trail("Root").dict().and_then(|d| d.get("Pages")).map(|p| (p.clone(), Dict::new())).into_iter().collect();
        while let Some((r, above)) = todo.pop() {
            if out.len() >= most || self.clock.over() { break } if let Obj::Ref(n) = r { if !seen.insert(n) { continue } } let o = self.get(&r); let Some(d) = o.dict() else { continue };
            let mut d = d.clone(); for k in DOWN { if !d.contains_key(k) { if let Some(v) = above.get(k) { d.insert(k.into(), v.clone()); } } }
            if d.contains_key("Kids") { if todo.len() > 1_000_000 { break } let own: Dict = DOWN.iter().filter_map(|k| Some(((*k).into(), d.get(*k)?.clone()))).collect(); for k in self.key(&d, "Kids").arr().iter().rev() { todo.push((k.clone(), own.clone())) } } else { out.push(d) }
        }
        if out.is_empty() { self.scan().ok(); out = self.of_type("Page").into_iter().filter_map(|o| o.dict().cloned()).take(most).collect() } out
    }
}

// ---------- packing ----------
/// What was zipped, as far as it goes: a file cut short still gives its beginning.
pub fn inflate(v: &[u8], most: usize) -> Vec<u8> {
    use miniz_oxide::inflate::{decompress_to_vec_with_limit as raw, decompress_to_vec_zlib_with_limit as zlib};
    let a = match zlib(v, most) { Ok(o) => return o, Err(e) => e.output }; if v.len() < 3 { return a } let b = match raw(&v[2..], most) { Ok(o) => o, Err(e) => e.output }; if b.len() > a.len() { b } else { a }
}
fn undo(v: Vec<u8>, kind: usize, colors: usize, bits: usize, cols: usize) -> Vec<u8> {
    if kind < 2 || colors > 64 || bits > 32 || cols > 1 << 24 { return v } let bpp = (colors * bits).div_ceil(8).max(1); let row = (colors * bits * cols).div_ceil(8).max(1);
    if kind == 2 { let mut v = v; if bits == 8 { for r in v.chunks_mut(row) { for i in bpp..r.len() { r[i] = r[i].wrapping_add(r[i - bpp]) } } } return v }
    let mut out: Vec<u8> = Vec::with_capacity(v.len()); let mut up = vec![0u8; row];
    for r in v.chunks(row + 1) {
        let mut cur = vec![0u8; row]; let n = r.len() - 1;
        for i in 0..n { let (a, b, c) = (if i >= bpp { cur[i - bpp] } else { 0 }, up[i], if i >= bpp { up[i - bpp] } else { 0 });
            let g = match r[0] { 1 => a, 2 => b, 3 => ((a as u16 + b as u16) / 2) as u8, 4 => { let (p, x, y, z) = (a as i32 + b as i32 - c as i32, a as i32, b as i32, c as i32); let (pa, pb, pc) = ((p - x).abs(), (p - y).abs(), (p - z).abs()); if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c } } _ => 0 }; cur[i] = r[1 + i].wrapping_add(g) }
        out.extend(&cur[..n]); up = cur;
    }
    out
}
fn lzw(v: &[u8], early: u32, most: usize) -> Vec<u8> {
    let mut o: Vec<u8> = vec![]; let mut t: Vec<(usize, usize)> = vec![]; let (mut acc, mut n, mut w) = (0u32, 0, 9); let mut last: Option<(usize, usize)> = None; // each entry is a piece of what is already out
    for c in v {
        acc = acc << 8 | *c as u32; n += 8; if n < w { continue } n -= w; let k = acc >> n & ((1 << w) - 1); acc &= (1 << n) - 1; if o.len() > most { break }
        if k == 256 { t.clear(); w = 9; last = None; continue } if k == 257 { break } let s = o.len();
        if k < 256 { o.push(k as u8) } else if let Some(&(a, l)) = t.get(k as usize - 258) { for i in a..a + l { o.push(o[i]) } } else if let Some((a, l)) = last.filter(|_| k as usize == 258 + t.len()) { for i in a..a + l { o.push(o[i]) } o.push(o[a]) } else { break }
        if let Some((a, l)) = last { if t.len() < 3838 { t.push((a, l + 1)) } } last = Some((s, o.len() - s)); let size = t.len() as u32 + 258 + early; w = if size >= 2048 { 12 } else if size >= 1024 { 11 } else if size >= 512 { 10 } else { 9 };
    }
    o
}
fn a85(v: &[u8]) -> Vec<u8> {
    let mut o = vec![]; let (mut a, mut n) = (0u32, 0); let v = v.strip_prefix(b"<~").unwrap_or(v);
    for c in v { match c { b'z' if n == 0 => o.extend([0; 4]), b'!'..=b'u' => { a = a.wrapping_mul(85).wrapping_add((c - 33) as u32); n += 1; if n == 5 { o.extend(a.to_be_bytes()); a = 0; n = 0 } } b'~' => break, _ => {} } }
    if n > 1 { for _ in n..5 { a = a.wrapping_mul(85).wrapping_add(84) } o.extend(&a.to_be_bytes()[..n - 1]) } o
}
