//! The text of a scene. One line makes one thing; any number in it can move with the time `t`.
use crate::{flat::{self, Board, Sheet}, math::*, scene::*, Res};
use std::{collections::HashMap, rc::Rc};

// ---- words

#[derive(Clone, Debug, PartialEq)]
pub enum Tk { Num(f32), Col(V3), Word(Rc<str>), Str(Rc<str>), Sym(&'static str), Eol }
#[derive(Clone, Debug)]
pub struct Tok { pub k: Tk, /** a space before it */ pub sp: bool, pub line: u32, /** where it is in the text */ pub a: u32, pub b: u32 }

const SYMS: [&str; 23] = ["<=", ">=", "==", "!=", "+", "-", "*", "/", "%", "^", "(", ")", "{", "}", ",", "=", "<", ">", "?", ":", "[", "]", ";"];
fn hex(s: &str) -> Option<V3> { let v = u32::from_str_radix(s, 16).ok()?; let c = |x: u32| x as f32 / 255.0; match s.len() { 6 => Some(light(v3(c(v >> 16), c(v >> 8 & 255), c(v & 255)))), 3 => Some(light(v3(c((v >> 8) * 17), c((v >> 4 & 15) * 17), c((v & 15) * 17)))), _ => None } }
pub fn lex(s: &str) -> Res<Vec<Tok>> {
    let b = s.as_bytes(); let (mut i, mut line, mut o, mut sp) = (0, 1u32, vec![], true);
    while i < b.len() {
        let c = b[i]; let a = i; let mut put = |k: Tk, a: usize, e: usize, sp: &mut bool| { o.push(Tok { k, sp: *sp, line, a: a as u32, b: e as u32 }); *sp = false };
        match c {
            b'\n' => { put(Tk::Eol, i, i + 1, &mut sp); line += 1; i += 1; sp = true }
            b' ' | b'\t' | b'\r' => { i += 1; sp = true }
            b'#' => { let mut e = i + 1; while e < b.len() && b[e].is_ascii_alphanumeric() { e += 1 } if let Some(v) = s.get(i + 1..e).and_then(hex) { put(Tk::Col(v), a, e, &mut sp); i = e } else if e == i + 1 && o.last().map_or(true, |t: &Tok| t.k != Tk::Eol || true) { while i < b.len() && b[i] != b'\n' { i += 1 } } else { while i < b.len() && b[i] != b'\n' { i += 1 } } }
            b'"' => { let mut e = i + 1; while e < b.len() && b[e] != b'"' && b[e] != b'\n' { e += 1 } if b.get(e) != Some(&b'"') { return Err(format!("line {line}: this \" is never closed")) } put(Tk::Str(s[i + 1..e].into()), a, e + 1, &mut sp); i = e + 1 }
            b'0'..=b'9' | b'.' if c != b'.' || b.get(i + 1).is_some_and(|x| x.is_ascii_digit()) => { let mut e = i; while e < b.len() && (b[e].is_ascii_digit() || b[e] == b'.') { e += 1 } if e < b.len() && (b[e] == b'e' || b[e] == b'E') && b.get(e + 1).is_some_and(|x| x.is_ascii_digit() || *x == b'-') { e += 2; while e < b.len() && b[e].is_ascii_digit() { e += 1 } } put(Tk::Num(s[i..e].parse().map_err(|_| format!("line {line}: {} is not a number", &s[i..e]))?), a, e, &mut sp); i = e }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => { let mut e = i; while e < b.len() && (b[e].is_ascii_alphanumeric() || b[e] == b'_') { e += 1 } put(Tk::Word(s[i..e].into()), a, e, &mut sp); i = e }
            _ => { let Some(y) = SYMS.iter().find(|y| s[i..].starts_with(**y)) else { return Err(format!("line {line}: I do not know the sign {}", s[i..].chars().next().unwrap_or('?'))) }; put(if *y == ";" { Tk::Eol } else { Tk::Sym(y) }, a, a + y.len(), &mut sp); i += y.len() }
        }
    }
    o.push(Tok { k: Tk::Eol, sp: true, line, a: i as u32, b: i as u32 }); Ok(o)
}

// ---- sentences

#[derive(Clone, Debug)]
pub enum Ex { N(f32), C(V3), S(Rc<str>), Var(Rc<str>), Un(char, Box<Ex>), Bin(&'static str, Box<Ex>, Box<Ex>), If(Box<Ex>, Box<Ex>, Box<Ex>), Call(Rc<str>, Vec<Ex>) }
#[derive(Clone, Debug)]
pub enum St {
    Let(Rc<str>, Ex, u32), Mat(Rc<str>, Vec<(Rc<str>, Vec<Ex>)>, u32),
    /// a head word, what follows it, the words with their own numbers, and what is between braces
    Do { head: Rc<str>, args: Vec<Ex>, words: Vec<(Rc<str>, Vec<Ex>)>, body: Option<Rc<Vec<St>>>, line: u32 },
    Shape(Rc<str>, Vec<Rc<str>>, Rc<Vec<St>>), If(Ex, Rc<Vec<St>>, Rc<Vec<St>>, u32), Pixels(Vec<Rc<str>>, Vec<(char, Rc<Vec<St>>)>, Vec<(Rc<str>, Vec<Ex>)>, u32),
}
const MATTER: [&str; 11] = ["matte", "plastic", "metal", "glass", "glow", "mirror", "clay", "wax", "paint", "velvet", "ceramic"];
const WORDS: [&str; 41] = ["at", "turn", "scale", "round", "height", "depth", "bevel", "thick", "look", "lens", "blur", "focus", "strength", "color", "size", "rough", "coat", "ior", "deep", "soft", "bump", "checker", "wood", "marble", "noise", "lines", "as", "top", "hidden", "closed", "curve", "sit", "align", "spacing", "exposure", "bloom", "shutter", "from", "flat", "detail", "fade"];
/// Heads for things cut out of a sheet. The words that go with them only mean something on their own lines, so that no other scene has to give up a name.
pub const FLAT: [&str; 6] = ["sheet", "case", "board", "hole", "engrave", "add"];
fn extra(head: &str) -> &'static [&'static str] { match head { "sheet" => &["kerf", "tabs", "margin", "play", "apart", "laid"], "case" => &["open", "lid", "inside", "cells", "loose"], "board" => &["loose"], "melt" => &["fur", "fine", "strands", "scales", "all"], "grass" => &["strands"], "ball" | "box" | "tube" | "lathe" | "capsule" | "cone" | "cylinder" | "torus" => &["hard", "cut"], _ => &[] } }
fn special(w: &str) -> bool { MATTER.contains(&w) || WORDS.contains(&w) }

struct P { t: Vec<Tok>, i: usize }
impl P {
    fn k(&self) -> &Tk { &self.t[self.i].k }
    fn line(&self) -> u32 { self.t[self.i].line }
    fn sym(&self, s: &str) -> bool { matches!(self.k(), Tk::Sym(x) if *x == s) }
    fn eat(&mut self, s: &str) -> bool { if self.sym(s) { self.i += 1; true } else { false } }
    fn need(&mut self, s: &str) -> Res<()> { if self.eat(s) { Ok(()) } else { Err(format!("line {}: I expected {s} here", self.line())) } }
    fn lines(&mut self) { while *self.k() == Tk::Eol && self.i + 1 < self.t.len() { self.i += 1 } }
    fn end(&self) -> bool { self.i + 1 >= self.t.len() && *self.k() == Tk::Eol }

    /// `tight`: a space ends the number, as in `at 1 -2 x*3`.
    fn ex(&mut self, tight: bool) -> Res<Ex> {
        let c = self.bin(0, tight)?; if self.sym("?") && !(tight && self.t[self.i].sp) { self.i += 1; let a = self.ex(tight)?; self.need(":")?; let b = self.ex(tight)?; return Ok(Ex::If(c.into(), a.into(), b.into())) } Ok(c)
    }
    fn bin(&mut self, lv: usize, tight: bool) -> Res<Ex> {
        const LV: [&[&str]; 5] = [&["or"], &["and"], &["<", ">", "<=", ">=", "==", "!="], &["+", "-"], &["*", "/", "%"]]; if lv == LV.len() { return self.un(tight) } let mut a = self.bin(lv + 1, tight)?;
        loop { let sp = self.t[self.i].sp; let op = match self.k() { Tk::Sym(s) if LV[lv].contains(s) && !(tight && sp) => *s, Tk::Word(w) if !tight && lv < 2 && LV[lv].contains(&&**w) => LV[lv][0], _ => return Ok(a) }; self.i += 1; let b = self.bin(lv + 1, tight)?; a = Ex::Bin(op, a.into(), b.into()) }
    }
    fn un(&mut self, tight: bool) -> Res<Ex> { if self.eat("-") { return Ok(Ex::Un('-', self.un(tight)?.into())) } let a = self.one()?; if self.sym("^") && !(tight && self.t[self.i].sp) { self.i += 1; return Ok(Ex::Bin("^", a.into(), self.un(tight)?.into())) } Ok(a) }
    fn one(&mut self) -> Res<Ex> {
        let line = self.line(); let k = self.k().clone(); self.i += 1;
        Ok(match k { Tk::Num(x) => Ex::N(x), Tk::Col(c) => Ex::C(c), Tk::Str(s) => Ex::S(s), Tk::Sym("(") => { let e = self.ex(false)?; self.need(")")?; e }
            Tk::Word(w) => if self.sym("(") && !self.t[self.i].sp { self.i += 1; let mut v = vec![]; while !self.sym(")") { v.push(self.ex(false)?); if !self.eat(",") { break } } self.need(")")?; if !FUNCS.contains(&&*w) { return Err(format!("line {line}: there is no {w}(){}", near(&w, FUNCS.iter().copied()))) } Ex::Call(w, v) } else { Ex::Var(w) },
            Tk::Eol => { self.i -= 1; return Err(format!("line {line}: something is missing at the end of this line")) } Tk::Sym(s) => { self.i -= 1; return Err(format!("line {line}: I did not expect {s} here")) } })
    }
    fn block(&mut self) -> Res<Vec<St>> { let line = self.line(); self.need("{")?; let mut v = vec![]; loop { self.lines(); if self.eat("}") { return Ok(v) } if self.end() { return Err(format!("line {line}: this {{ is never closed")) } v.push(self.st()?) } }
    fn words(&mut self, args: &mut Vec<Ex>, more: &[&str]) -> Res<Vec<(Rc<str>, Vec<Ex>)>> {
        let mut o: Vec<(Rc<str>, Vec<Ex>)> = vec![]; loop { if self.eat(",") { continue } match self.k().clone() { Tk::Eol | Tk::Sym("{") | Tk::Sym("}") => return Ok(o), Tk::Word(w) if (special(&w) || more.contains(&&*w)) && !(matches!(self.t[self.i + 1].k, Tk::Sym("(")) && !self.t[self.i + 1].sp) => { self.i += 1; o.push((w, vec![])) } _ => { let e = self.ex(true)?; match o.last_mut() { Some(x) => x.1.push(e), None => args.push(e) } } } }
    }
    fn st(&mut self) -> Res<St> {
        let line = self.line(); let Tk::Word(w) = self.k().clone() else { return Err(format!("line {line}: a line starts with a word, like box or camera")) }; self.i += 1;
        if self.sym("=") { self.i += 1; if special(&w) || HEADS.contains(&&*w) { return Err(format!("line {line}: {w} already means something, choose another name")) } if let Tk::Word(k) = self.k().clone() { if MATTER.contains(&&*k) { let mut none = vec![]; let v = self.words(&mut none, &[])?; return Ok(St::Mat(w, v, line)) } } let e = self.ex(false)?; if let Tk::Word(k) = self.k() { if special(k) { let mut none = vec![]; let mut v = vec![("as".into(), vec![e])]; v.extend(self.words(&mut none, &[])?); return Ok(St::Mat(w, v, line)) } } return Ok(St::Let(w, e, line)) }
        match &*w {
            "shape" => { let Tk::Word(n) = self.k().clone() else { return Err(format!("line {line}: a shape needs a name")) }; self.i += 1; if HEADS.contains(&&*n) || special(&n) { return Err(format!("line {line}: {n} already means something, choose another name")) } let mut p = vec![]; while let Tk::Word(x) = self.k().clone() { p.push(x); self.i += 1; self.eat(","); } Ok(St::Shape(n, p, Rc::new(self.block()?))) }
            "if" => { let c = self.ex(false)?; let a = self.block()?; let save = self.i; self.lines(); let b = if matches!(self.k(), Tk::Word(x) if &**x == "else") { self.i += 1; if matches!(self.k(), Tk::Word(x) if &**x == "if") { vec![self.st()?] } else { self.block()? } } else { self.i = save; vec![] }; Ok(St::If(c, a.into(), b.into(), line)) }
            "pixels" => { let mut none = vec![]; let ws = self.words(&mut none, &[])?; self.need("{")?; let (mut rows, mut kinds) = (vec![], vec![]); loop { self.lines(); if self.eat("}") { return Ok(St::Pixels(rows, kinds, ws, line)) } if self.end() { return Err(format!("line {line}: this {{ is never closed")) } let Tk::Str(s) = self.k().clone() else { return Err(format!("line {}: pixels holds rows between quotes, then what each sign is, like \"o\" {{ ball .5 }}", self.line())) }; self.i += 1; if self.sym("{") { let b = self.block()?; for c in s.chars() { kinds.push((c, Rc::new(b.clone()))); } } else { rows.push(s) } } }
            _ => { let mut args = vec![]; let words = self.words(&mut args, extra(&w))?; let body = if self.sym("{") { Some(Rc::new(self.block()?)) } else { None }; if !matches!(self.k(), Tk::Eol | Tk::Sym("}")) { return Err(format!("line {}: I did not expect this here", self.line())) } Ok(St::Do { head: w, args, words, body, line }) }
        }
    }
}
pub fn parse(s: &str) -> Res<Vec<St>> { let mut p = P { t: lex(s)?, i: 0 }; let mut v = vec![]; loop { p.lines(); if p.end() { return Ok(v) } v.push(p.st()?) } }

/// The word closest to a misspelled one.
fn near<'a>(w: &str, list: impl Iterator<Item = &'a str>) -> String {
    let d = |a: &str, b: &str| { let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect()); let mut r: Vec<usize> = (0..=b.len()).collect(); for i in 1..=a.len() { let mut p = r[0]; r[0] = i; for j in 1..=b.len() { let t = r[j]; r[j] = (r[j] + 1).min(r[j - 1] + 1).min(p + (a[i - 1] != b[j - 1]) as usize); p = t } } r[b.len()] };
    let same = |x: &str| w.bytes().zip(x.bytes()).take_while(|(a, b)| a == b).count(); list.map(|x| (d(w, x), usize::MAX - same(x), x)).min().filter(|x| x.0 <= 2 && x.0 < w.len()).map_or(String::new(), |x| format!(". Did you mean {}?", x.2))
}

// ---- numbers

#[derive(Clone, Debug)]
pub enum Val { N(f32), C(V3), S(Rc<str>), M(Rc<Mat>) }
const FUNCS: [&str; 30] = ["sin", "cos", "tan", "abs", "min", "max", "floor", "ceil", "sqrt", "mod", "clamp", "mix", "smooth", "rand", "noise", "ease", "pop", "drop", "atan", "sign", "hsl", "exp", "log", "tri", "step", "len", "pulse", "fract", "spring", "rgb"];
const NAMES: [(&str, u32); 14] = [("white", 0xffffff), ("black", 0x0c0c0d), ("grey", 0x808080), ("gray", 0x808080), ("red", 0xe3262e), ("orange", 0xff4f00), ("yellow", 0xffd23f), ("green", 0x2fae5a), ("blue", 0x2f6fe4), ("purple", 0x7a4fe0), ("pink", 0xff6fa5), ("brown", 0x6b4327), ("cream", 0xf2e6d8), ("bone", 0xe9eaec)];
type Env2 = Vec<(Rc<str>, Val)>;
pub struct Cx { pub env: Env2, pub shapes: HashMap<Rc<str>, (Vec<Rc<str>>, Rc<Vec<St>>)>, line: u32, /** the words that only this line knows */ more: &'static [&'static str] }
impl Cx {
    fn no<T>(&self, s: String) -> Res<T> { Err(format!("line {}: {s}", self.line)) }
    fn get(&self, w: &str) -> Option<Val> { self.env.iter().rev().find(|x| &*x.0 == w).map(|x| x.1.clone()).or_else(|| NAMES.iter().find(|x| x.0 == w).map(|x| Val::C(light(v3((x.1 >> 16) as f32 / 255.0, (x.1 >> 8 & 255) as f32 / 255.0, (x.1 & 255) as f32 / 255.0))))).or_else(|| ["studio", "day", "dark"].contains(&w).then(|| Val::S(w.into()))) }
    pub fn val(&self, e: &Ex) -> Res<Val> {
        Ok(match e { Ex::N(x) => Val::N(*x), Ex::C(c) => Val::C(*c), Ex::S(s) => Val::S(s.clone()), Ex::Var(w) => match self.get(w) { Some(v) => v, None => return self.no(format!("I do not know {w}{}", near(w, self.env.iter().map(|x| &*x.0).chain(self.more.iter().copied()).chain(WORDS).chain(MATTER).chain(NAMES.iter().map(|x| x.0))))) },
            Ex::Un(_, a) => match self.val(a)? { Val::N(x) => Val::N(-x), Val::C(c) => Val::C(-c), _ => return self.no("only a number can have a minus".into()) },
            Ex::If(c, a, b) => if self.num(c)? != 0.0 { self.val(a)? } else { self.val(b)? },
            Ex::Bin(op, a, b) => { let (a, b) = (self.val(a)?, self.val(b)?); match (a, b) {
                (Val::N(a), Val::N(b)) => { let t = |x: bool| if x { 1.0 } else { 0.0 }; Val::N(match *op { "+" => a + b, "-" => a - b, "*" => a * b, "/" => a / b, "%" => a.rem_euclid(b), "^" => a.powf(b), "<" => t(a < b), ">" => t(a > b), "<=" => t(a <= b), ">=" => t(a >= b), "==" => t((a - b).abs() < 1e-6), "!=" => t((a - b).abs() >= 1e-6), "and" => t(a != 0.0 && b != 0.0), _ => t(a != 0.0 || b != 0.0) }) }
                (Val::C(a), Val::C(b)) => Val::C(match *op { "+" => a + b, "-" => a - b, "*" => a * b, _ => return self.no("colours can be added, taken away or multiplied".into()) }), (Val::C(a), Val::N(b)) | (Val::N(b), Val::C(a)) => Val::C(match *op { "*" => a * b, "/" => a / b, "+" => a + V3::all(b), "-" => a - V3::all(b), _ => return self.no("a colour can only be multiplied by a number".into()) }),
                (Val::S(a), Val::S(b)) => match *op { "==" => Val::N((a == b) as u8 as f32), "+" => Val::S(format!("{a}{b}").into()), _ => return self.no("two texts can only be joined or compared".into()) }, (Val::S(a), Val::N(b)) if *op == "+" => Val::S(format!("{a}{b}").into()), _ => return self.no("these two do not go together".into()) } }
            Ex::Call(f, v) => { if &**f == "mix" && v.len() == 3 { if let (Val::C(a), Val::C(b)) = (self.val(&v[0])?, self.val(&v[1])?) { return Ok(Val::C(a.mix(b, self.num(&v[2])?.clamp(0.0, 1.0)))) } } let a = v.iter().map(|x| self.num(x)).collect::<Res<Vec<f32>>>()?; let g = |i: usize, d: f32| a.get(i).copied().unwrap_or(d); if a.is_empty() && &**f != "rand" { return self.no(format!("{f}() needs a number")) } let x = g(0, 0.0);
                // how far between two times
                let span = || ((x - g(1, 0.0)) / (g(2, 1.0) - g(1, 0.0)).max(1e-6)).clamp(0.0, 1.0); let u = |i: f32, j: f32, k: f32| hash2(hash2(i.to_bits(), j.to_bits()), k.to_bits()) as f32 / 4_294_967_296.0;
                Val::N(match &**f { "sin" => x.sin(), "cos" => x.cos(), "tan" => x.tan(), "abs" => x.abs(), "min" => a.iter().copied().fold(f32::INFINITY, f32::min), "max" => a.iter().copied().fold(f32::NEG_INFINITY, f32::max), "floor" => x.floor(), "ceil" => x.ceil(), "sqrt" => x.max(0.0).sqrt(), "mod" => x.rem_euclid(g(1, 1.0)), "clamp" => x.clamp(g(1, 0.0), g(2, 1.0).max(g(1, 0.0))), "mix" => x + (g(1, 1.0) - x) * g(2, 0.5), "exp" => x.exp(), "log" => x.max(1e-30).ln(), "atan" => if a.len() > 1 { x.atan2(a[1]) } else { x.atan() }, "sign" => if x < 0.0 { -1.0 } else { 1.0 }, "step" => (x >= g(1, 0.0)) as u8 as f32, "fract" => x - x.floor(), "len" => a.iter().map(|v| v * v).sum::<f32>().sqrt(),
                    "smooth" => { let k = ((g(2, x) - x) / (g(1, 1.0) - x).abs().max(1e-6) * (g(1, 1.0) - x).signum()).clamp(0.0, 1.0); k * k * (3.0 - 2.0 * k) } "tri" => { let k = (x / g(1, 1.0)).rem_euclid(1.0); 1.0 - (k * 2.0 - 1.0).abs() } "pulse" => { let k = (x - g(1, 0.0)) / g(2, 1.0); if (0.0..1.0).contains(&k) { (k * std::f32::consts::PI).sin() } else { 0.0 } }
                    "ease" => { let k = span(); if k < 0.5 { 4.0 * k * k * k } else { 1.0 - (2.0 - 2.0 * k).powi(3) / 2.0 } } "pop" => { let k = span() - 1.0; 1.0 + 2.70158 * k * k * k + 1.70158 * k * k } "spring" => { let k = span(); if k >= 1.0 { 1.0 } else { 1.0 - (-6.0 * k).exp() * (k * 18.0).cos() } }
                    "drop" => { let k = 1.0 - span(); let (n, d) = (7.5625, 2.75); let q = 1.0 - k; 1.0 - (if q < 1.0 / d { n * q * q } else if q < 2.0 / d { let q = q - 1.5 / d; n * q * q + 0.75 } else if q < 2.5 / d { let q = q - 2.25 / d; n * q * q + 0.9375 } else { let q = q - 2.625 / d; n * q * q + 0.984375 }) }
                    "rand" => u(x, g(1, 0.0), g(2, 0.0)), "noise" => crate::trace::noise(v3(x, g(1, 0.37), g(2, 0.71))) * 2.0 - 1.0,
                    "hsl" => { let (h, s, l) = (x.rem_euclid(1.0) * 6.0, g(1, 1.0), g(2, 0.5)); let c = (1.0 - (2.0 * l - 1.0).abs()) * s; let q = c * (1.0 - (h.rem_euclid(2.0) - 1.0).abs()); let m = l - c * 0.5; let (r, gg, b) = match h as i32 { 0 => (c, q, 0.0), 1 => (q, c, 0.0), 2 => (0.0, c, q), 3 => (0.0, q, c), 4 => (q, 0.0, c), _ => (c, 0.0, q) }; return Ok(Val::C(light(v3(r + m, gg + m, b + m)))) } "rgb" => return Ok(Val::C(light(v3(x, g(1, 0.0), g(2, 0.0))))), _ => return self.no(format!("there is no {f}()")) }) } })
    }
    pub fn num(&self, e: &Ex) -> Res<f32> { match self.val(e)? { Val::N(x) if x.is_finite() => Ok(x), Val::N(_) => self.no("this number is not finite: something is divided by zero".into()), Val::C(_) => self.no("I expected a number, this is a colour".into()), Val::S(_) => self.no("I expected a number, this is a text".into()), Val::M(_) => self.no("I expected a number, this is a matter".into()) } }
}
/// The numbers given to a word.
struct Nums { n: Vec<f32>, c: Vec<V3>, s: Vec<Rc<str>>, m: Option<Rc<Mat>> }
impl Nums { fn at(&self, i: usize, d: f32) -> f32 { self.n.get(i).copied().unwrap_or(d) } fn vec(&self, d: V3) -> V3 { if self.n.is_empty() { d } else { v3(self.n[0], self.at(1, 0.0), self.at(2, 0.0)) } } }

// ---- the stage

pub const HEADS: [&str; 36] = ["melt", "grass", "box", "ball", "cylinder", "cone", "capsule", "torus", "plane", "floor", "text", "tube", "path", "mesh", "lathe", "group", "repeat", "camera", "sky", "sun", "light", "panel", "back", "size", "seconds", "fps", "film", "shape", "if", "else", "pixels", "blend", "cut", "ball", "bake", "t"];
/// What the picture is, besides what is in it.
#[derive(Clone, Copy, Debug)]
pub struct Look { pub w: usize, pub h: usize, pub secs: f32, pub fps: f32, pub exposure: f32, pub bloom: f32, /** the part of a frame during which the shutter is open */ pub shutter: f32 }
impl Default for Look { fn default() -> Look { Look { w: 1920, h: 1080, secs: 0.0, fps: 30.0, exposure: 0.0, bloom: 0.06, shutter: 0.5 } } }

/// Something a line of the text put on the stage.
#[derive(Clone, Debug)]
pub struct Thing { pub shape: usize, pub mat: Mat, pub m: M34, pub line: u32, pub hidden: bool, pub grain: V3, /** the same at every time for the same line, the same turn of a repeat, the same sign of a drawing */ pub key: u64 }
#[derive(Clone, Debug, Default)]
pub struct Stage { pub things: Vec<Thing>, /** what is cut out of a sheet, as it is cut */ pub boards: Rc<Vec<Board>>, pub sheet: Option<Sheet>, /** whether the text places the camera itself */ pub aimed: bool, pub cam: Camera, pub sky: Option<Sky>, pub look: Look }

/// Makes shapes once and remembers them: the same words always give the same shape.
#[derive(Default)]
pub struct Maker { pub shapes: crate::bvh::Shapes, pub meshes: Vec<crate::geom::Mesh>, pub known: HashMap<String, usize>, /** boards whose joints are already worked out */ pub joined: HashMap<u64, Rc<Vec<Board>>>, pub files: HashMap<String, Vec<u8>>, /** what melts together, already made: the matter and the shape of each piece */ pub sets: HashMap<String, Rc<Vec<(usize, usize)>>> }
impl Maker {
    pub fn get(&mut self, key: String, f: impl FnOnce(&mut Maker) -> Res<crate::geom::Mesh>) -> Res<usize> { if let Some(&i) = self.known.get(&key) { return Ok(i) } let m = f(self)?; if m.tri.is_empty() { return Err("this shape is empty".into()) } if m.p.iter().any(|p| !p.finite()) { return Err("this shape has points nowhere".into()) } let i = self.shapes.add(&m); self.meshes.push(m); self.known.insert(key, i); Ok(i) }
    /// The same for what takes long to make, a body and its fur: it is kept from one scene to the next, and from the sentence to the picture.
    pub fn grow(&mut self, id: String, f: impl FnOnce(&mut Maker) -> Vec<(usize, crate::geom::Mesh)>) -> Res<Rc<Vec<(usize, usize)>>> {
        if let Some(s) = self.sets.get(&id) { return Ok(s.clone()) }
        let there = KEPT.with(|k| { let mut k = k.borrow_mut(); k.clock += 1; let c = k.clock; k.all.get_mut(&id).map(|x| { x.0 = c; x.1.clone() }) });
        let g = match there { Some(g) => g, None => {
            let mut v = vec![]; for (piece, m) in f(self) { if m.tri.is_empty() { return Err("this shape is empty".into()) } if m.p.iter().any(|p| !p.finite()) { return Err("this shape has points nowhere".into()) } let mut s = crate::bvh::Shapes::default(); s.add(&m); v.push(Grown { piece, m, s }) }
            let g = Rc::new(v); KEPT.with(|k| { let mut k = k.borrow_mut(); let c = k.clock; k.all.insert(id.clone(), (c, g.clone())); while k.all.values().map(|x| x.1.iter().map(|y| y.m.tri.len()).sum::<usize>()).sum::<usize>() > 700_000 { let old = k.all.iter().min_by_key(|x| x.1.0).map(|x| x.0.clone()); match old { Some(o) if k.all[&o].0 < c => { k.all.remove(&o); } _ => break } } }); g } };
        let v = Rc::new(g.iter().map(|x| { let i = self.shapes.take(&x.s); self.meshes.push(x.m.clone()); (x.piece, i) }).collect::<Vec<_>>()); self.sets.insert(id, v.clone()); Ok(v)
    }
}
struct Grown { piece: usize, m: crate::geom::Mesh, s: crate::bvh::Shapes }
#[derive(Default)]
struct Kept { all: HashMap<String, (u64, Rc<Vec<Grown>>)>, clock: u64 }
thread_local! { static KEPT: std::cell::RefCell<Kept> = Default::default() }
pub fn key(n: &str, v: &[f32]) -> String { let mut s = n.to_string(); for x in v { s.push(' '); s.push_str(&format!("{:x}", x.to_bits())) } s }

fn mix(a: u64, b: u64) -> u64 { let mut x = (a ^ b.wrapping_mul(0x9e3779b97f4a7c15)).wrapping_add(0x9e3779b97f4a7c15); x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9); x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb); x ^ (x >> 31) }
/// A side: its name, its holes, what is engraved, and what is added to its outline.
type Side = (&'static str, Vec<flat::Part>, Vec<flat::Part>, Vec<flat::Part>);
pub struct Play<'a> { /** which turn of which repeat this is */ path: u64, keys: std::collections::HashSet<u64>, cx: Cx, mk: &'a mut Maker, boards: Vec<Board>, /** what is behind, kept until the light is known */ back: Option<(V3, V3)>, /** made of boards, in millimetres */ wide: bool, /** the sides being drawn on, with their holes and marks, and which one it is */ flat: Option<(Vec<Side>, usize)>, st: Stage, depth: usize, budget: usize, /** everything melts, whatever it is made of */ all: bool, /** what the whole is made of, and whether the rest is cast in it too, as in a statue */ like: Option<Rc<Mat>>, cast: bool, /** the shapes that are melting together, and those that stay as they are among them */ melt: Option<(Vec<crate::melt::Part>, Vec<(V3, f32)>)> }
/// Read the text at a time and put everything in its place.
pub fn play(prog: &[St], t: f32, mk: &mut Maker) -> Res<Stage> {
    let mut p = Play { path: 0, keys: Default::default(), cx: Cx { env: vec![], shapes: HashMap::new(), line: 0, more: &[] }, mk, boards: vec![], back: None, wide: prog.iter().any(|s| matches!(s, St::Do { head, .. } if ["sheet", "case", "board"].contains(&&**head))), flat: None, st: Stage::default(), depth: 0, budget: 200_000, all: false, like: None, cast: false, melt: None };
    // the length of the film is needed by the lines above the one that says it
    for s in prog { if let St::Do { head, args, .. } = s { if &**head == "seconds" { if let Some(Ex::N(x)) = args.first() { p.st.look.secs = *x } } } }
    let secs = p.st.look.secs; for (k, v) in [("t", t), ("T", if secs > 0.0 { t / secs } else { 0.0 }), ("pi", std::f32::consts::PI)] { p.cx.env.push((k.into(), Val::N(v))) } p.run(prog, &M34::ID, None)?; if let Some(b) = p.back { p.st.sky.get_or_insert_with(|| Sky::studio(1.0)).back = Some(b) } crate::forms::boards(&mut p.st, p.boards, p.mk)?; Ok(p.st)
}
impl Play<'_> {
    fn nums(&self, v: &[Ex]) -> Res<Nums> { let mut o = Nums { n: vec![], c: vec![], s: vec![], m: None }; for e in v { match self.cx.val(e)? { Val::N(x) => { if !x.is_finite() { return self.cx.no("this number is not finite: something is divided by zero".into()) } o.n.push(x) } Val::C(c) => o.c.push(c), Val::S(s) => o.s.push(s), Val::M(m) => o.m = Some(m) } } Ok(o) }
    /// The matter that a line describes, starting from the one around it.
    fn matter(&self, words: &[(Rc<str>, Vec<Ex>)], given: Option<Rc<Mat>>, around: Option<Rc<Mat>>) -> Res<Option<Rc<Mat>>> {
        let mut m: Option<Mat> = given.or(around).map(|m| *m); let d = Mat::default();
        for (w, v) in words {
            let a = self.nums(v)?; if &**w == "as" { if let Some(x) = &a.m { m = Some(**x) } else if let Some(c) = a.c.first() { m = Some(Mat { color: *c, ..d }) } continue } if let Some(x) = &a.m { m = Some(**x) } let c = a.c.first().copied(); if ["at", "turn", "scale", "round", "height", "depth", "bevel", "thick", "sit", "align", "spacing", "detail", "top", "closed", "curve", "flat", "size"].contains(&&**w) { if let Some(c) = c { m = Some(Mat { color: c, rough: 0.35, ..d }) } continue } let k = match &**w {
                "matte" => Mat { rough: a.at(0, 0.9), color: c.unwrap_or(d.color), ..d }, "plastic" => Mat { rough: a.at(0, 0.35), color: c.unwrap_or(d.color), ..d }, "metal" => Mat { metal: 1.0, rough: a.at(0, 0.25), color: c.unwrap_or(light(v3(0.93, 0.93, 0.94))), ..d }, "mirror" => Mat { metal: 1.0, rough: 0.0, color: c.unwrap_or(V3::all(0.96)), ..d }, "glass" => Mat { glass: 1.0, rough: a.at(0, 0.0), color: c.unwrap_or(ONE), ..d },
                "glow" => { let c = c.unwrap_or(ONE); Mat { glow: c * a.at(0, 5.0), color: c, ..d } } "clay" => Mat { rough: 0.95, velvet: 0.35, color: c.unwrap_or(light(v3(0.86, 0.82, 0.78))), ..d }, "wax" => Mat { rough: 0.35, soft: a.at(0, 0.1), color: c.unwrap_or(light(v3(0.95, 0.9, 0.85))), ..d }, "paint" => Mat { rough: 0.45, coat: 1.0, coat_rough: a.at(0, 0.03), color: c.unwrap_or(d.color), ..d }, "ceramic" => Mat { rough: 0.7, coat: 1.0, coat_rough: 0.06, color: c.unwrap_or(light(v3(0.96, 0.95, 0.93))), ..d }, "velvet" => Mat { rough: 1.0, velvet: a.at(0, 1.0), color: c.unwrap_or(d.color), ..d },
                _ => { let mut x = m.unwrap_or(d); match &**w { "rough" => x.rough = a.at(0, 0.5).clamp(0.0, 1.0), "coat" => { x.coat = a.at(0, 1.0).clamp(0.0, 1.0); x.coat_rough = a.at(1, 0.03) } "ior" => x.ior = a.at(0, 1.5).max(1.0001), "deep" => x.deep = a.at(0, 1.0).max(1e-4), "soft" => x.soft = a.at(0, 0.1).max(0.0), "bump" => x.bump = a.at(0, 0.3), "fade" => x.fade = a.at(0, 50.0).max(0.0), "color" => if let Some(c) = c { x.color = c; if x.glow.lum() > 0.0 { x.glow = c * (x.glow.top() / c.top().max(1e-6)) } },
                    "checker" => x.pat = Pattern::Checker(c.unwrap_or(V3::all(0.02)), a.at(0, 1.0).max(1e-4)), "noise" => x.pat = Pattern::Noise(c.unwrap_or(x.color), a.at(0, 1.0).max(1e-4), 0.0), "wood" => x.pat = Pattern::Wood(c.unwrap_or(x.color * 0.35), a.at(0, 1.0).max(1e-4)), "marble" => x.pat = Pattern::Marble(c.unwrap_or(V3::all(0.05)), a.at(0, 1.0).max(1e-4)), "lines" => x.pat = Pattern::Lines(c.unwrap_or(V3::all(0.5)), a.at(0, 1.0).max(1e-4), a.at(1, 0.02)), _ => continue } x } }; m = Some(k);
        }
        Ok(m.map(|mut m| { if m.bump > 0.0 { m.pat = match m.pat { Pattern::Noise(c, s, _) => Pattern::Noise(c, s, m.bump), Pattern::None => Pattern::Noise(m.color, 0.3, m.bump), p => p } } Rc::new(m) }))
    }
    fn place(&self, words: &[(Rc<str>, Vec<Ex>)], around: &M34) -> Res<M34> {
        let (mut p, mut r, mut s) = (ZERO, M34::ID, ONE); for (w, v) in words { match &**w { "at" => p = self.nums(v)?.vec(ZERO), "turn" => { let a = self.nums(v)?; let y = |d: f32| M34::turn(v3(0.0, 1.0, 0.0), d); r = if a.n.len() < 2 && self.flat.is_some() { M34::turn(v3(0.0, 0.0, 1.0), a.at(0, 0.0)) } else if a.n.len() < 2 { y(a.at(0, 0.0)) } else { y(a.n[1]).mul(&M34::turn(v3(1.0, 0.0, 0.0), a.n[0])).mul(&M34::turn(v3(0.0, 0.0, 1.0), a.at(2, 0.0))) } } "scale" => { let a = self.nums(v)?; s = if a.n.len() < 2 { V3::all(a.at(0, 1.0)) } else { v3(a.n[0], a.n[1], a.at(2, 1.0)) } } _ => {} } } Ok(around.mul(&M34::mov(p)).mul(&r).mul(&M34::scale(s)))
    }
    fn run(&mut self, body: &[St], m: &M34, mat: Option<Rc<Mat>>) -> Res<()> { let n = self.cx.env.len(); for s in body { self.one(s, m, mat.clone())? } self.cx.env.truncate(n.max(if self.depth == 0 { self.cx.env.len() } else { n })); Ok(()) }
    /// `turn`: what tells this time from the others.
    fn sub(&mut self, turn: u64, body: &[St], m: &M34, mat: Option<Rc<Mat>>) -> Res<()> { let was = self.path; self.path = mix(was, turn); let r = self.within(body, m, mat); self.path = was; r }
    fn key(&mut self, line: u32) -> u64 { let mut k = mix(self.path, line as u64 | 1 << 40); while !self.keys.insert(k) { k = mix(k, 1) } k }
    fn within(&mut self, body: &[St], m: &M34, mat: Option<Rc<Mat>>) -> Res<()> { self.depth += 1; if self.depth > 40 { return self.cx.no("shapes are inside themselves too many times".into()) } let r = self.run(body, m, mat); self.depth -= 1; r }
    fn set(&mut self, n: &Rc<str>, v: Val) { let from = 0; if let Some(x) = self.cx.env[from..].iter_mut().rev().find(|x| x.0 == *n) { x.1 = v } else { self.cx.env.push((n.clone(), v)) } }
    fn one(&mut self, s: &St, m: &M34, mat: Option<Rc<Mat>>) -> Res<()> {
        if self.budget == 0 { return self.cx.no("this scene never ends: a repeat is too large".into()) } self.budget -= 1;
        match s {
            St::Let(n, e, l) => { self.cx.line = *l; let v = self.cx.val(e)?; self.set(n, v) }
            St::Mat(n, w, l) => { self.cx.line = *l; if let Some(x) = self.matter(w, None, None)? { self.set(n, Val::M(x)) } }
            St::Shape(n, p, b) => { self.cx.shapes.insert(n.clone(), (p.clone(), b.clone())); }
            St::If(c, a, b, l) => { self.cx.line = *l; if self.cx.num(c)? != 0.0 { self.sub(1, a, m, mat)? } else { self.sub(2, b, m, mat)? } }
            St::Pixels(rows, kinds, words, l) => { self.cx.line = *l; let w = rows.iter().map(|r| r.chars().count()).max().unwrap_or(0) as f32; let h = rows.len() as f32; let own = self.matter(words, None, mat.clone())?; let base = self.place(words, m)?; let n = self.cx.env.len(); for k in ["col", "row", "n"] { self.cx.env.push((k.into(), Val::N(0.0))) } let mut c = 0.0;
                for (j, r) in rows.iter().enumerate() { for (i, ch) in r.chars().enumerate() { let Some((_, b)) = kinds.iter().find(|k| k.0 == ch) else { continue }; for (q, v) in [i as f32, j as f32, c].into_iter().enumerate() { self.cx.env[n + q].1 = Val::N(v) } c += 1.0; let b = b.clone(); self.sub((*l as u64) << 32 | c as u64, &b, &base.mul(&M34::mov(v3(i as f32 - (w - 1.0) * 0.5, h - 1.0 - j as f32, 0.0))), own.clone())? } } self.cx.env.truncate(n) }
            St::Do { head, args, words, body, line } => { self.cx.line = *line; self.cx.more = extra(head); self.act(head, args, words, body.as_ref(), *line, m, mat)? }
        } Ok(())
    }
    fn act(&mut self, head: &Rc<str>, args: &[Ex], words: &[(Rc<str>, Vec<Ex>)], body: Option<&Rc<Vec<St>>>, line: u32, m: &M34, mat: Option<Rc<Mat>>) -> Res<()> {
        let has = |w: &str| words.iter().find(|x| &*x.0 == w); macro_rules! word { ($w:expr) => { match has($w) { Some(x) => Some(self.nums(&x.1)?), None => None } } } macro_rules! num { ($w:expr, $d:expr) => { match has($w) { Some(x) => self.nums(&x.1)?.at(0, $d), None => $d } } }
        if let Some((p, b)) = self.cx.shapes.get(head).cloned() { // a shape of the user's own: its first numbers go to its names
            let vals = args.iter().map(|e| self.cx.val(e)).collect::<Res<Vec<_>>>()?; let given = vals.iter().skip(p.len()).find_map(|v| if let Val::M(m) = v { Some(m.clone()) } else { None }); let own = self.matter(words, given, mat)?; let at = self.place(words, m)?; let n = self.cx.env.len(); for (i, k) in p.iter().enumerate() { let Some(v) = vals.get(i) else { return self.cx.no(format!("{head} needs {} numbers: {}", p.len(), p.join(", "))) }; self.cx.env.push((k.clone(), v.clone())) } let r = self.sub((line as u64) << 32, &b, &at, own); self.cx.env.truncate(n); return r }
        if let Some((sides, on)) = &self.flat { if let Some(i) = sides.iter().position(|x| x.0 == &**head) { let was = *on; self.flat.as_mut().unwrap().1 = i; if let Some(b) = body { let b = b.clone(); self.sub((line as u64) << 32, &b, m, None)? } self.flat.as_mut().unwrap().1 = was; return Ok(()) } if was_side(head) { return self.cx.no(format!("there is no {head} here{}", if sides[0].0 == "board" { ": a board has one face, write the hole directly" } else { ": this case is open" })) } if !["repeat", "group", "hole", "engrave", "add"].contains(&&**head) { return self.cx.no(format!("a board only takes hole, engrave and add, not {head}")) } }
        let a = self.nums(args)?; let look = &mut self.st.look;
        match &**head {
            "size" => { (look.w, look.h) = ((a.at(0, 1920.0) as usize).clamp(8, 8192), (a.at(1, 1080.0) as usize).clamp(8, 8192)); return Ok(()) } "seconds" => { look.secs = a.at(0, 0.0).clamp(0.0, 600.0); return Ok(()) } "fps" => { look.fps = a.at(0, 30.0).clamp(1.0, 120.0); return Ok(()) }
            "film" => { let (e, b, s) = (num!("exposure", self.st.look.exposure), num!("bloom", self.st.look.bloom), num!("shutter", self.st.look.shutter)); (self.st.look.exposure, self.st.look.bloom, self.st.look.shutter) = (e, b, s); return Ok(()) }
            "camera" => { self.st.aimed = true; let l = word!("look").map(|x| x.vec(ZERO)); let up = num!("turn", 0.0); let c = Camera { at: m.point(a.vec(v3(5.0, 3.5, 8.0))), look: m.point(l.unwrap_or(v3(0.0, 0.5, 0.0))), up: v3(0.0, 1.0, 0.0), lens: num!("lens", 50.0).clamp(4.0, 2000.0), blur: num!("blur", 0.0).max(0.0), focus: None }; let f = (c.look - c.at).norm(); let focus = word!("focus").map(|x| if x.n.len() >= 3 { (m.point(x.vec(ZERO)) - c.at).dot(f) } else { x.at(0, 1.0) }.max(1e-3)); let u = if up != 0.0 { M34::turn(f, up).dir(c.up) } else if f.y.abs() > 0.999 { v3(0.0, 0.0, -1.0) } else { c.up }; self.st.cam = Camera { focus, up: u, ..c }; return Ok(()) }
            "sky" => { let k = num!("strength", 1.0); let s = match args.first() { Some(Ex::Var(w)) if &**w == "studio" => Sky::studio(k), Some(Ex::Var(w)) if &**w == "dark" => Sky { top: ZERO, side: ZERO, below: ZERO, ..Sky::default() }, Some(Ex::Var(w)) if &**w == "day" => { let c = |h: u32| light(v3((h >> 16) as f32 / 255.0, (h >> 8 & 255) as f32 / 255.0, (h & 255) as f32 / 255.0)); Sky { top: c(0x3f78c9) * k, side: c(0xcfe2f2) * (1.1 * k), below: c(0x6d6a63) * (0.6 * k), ..Sky::default() } }
                _ => { let c = |i: usize| a.c.get(i).or(a.c.last()).copied().unwrap_or(ONE) * k; Sky { top: c(0), side: c(1), below: c(2) * if a.c.len() > 2 { 1.0 } else { 0.5 }, ..Sky::default() } } }; let old = self.st.sky.take(); self.st.sky = Some(match old { Some(o) => Sky { sun: o.sun, back: o.back, panels: o.panels.into_iter().chain(s.panels).collect(), ..s }, None => s }); return Ok(()) }
            "back" => { let t = a.c.first().copied().unwrap_or(ZERO); self.back = Some((t, a.c.get(1).copied().unwrap_or(t))); return Ok(()) }
            "sun" | "panel" => { let c = word!("color").and_then(|x| x.c.first().copied()).or(a.c.first().copied()).unwrap_or(ONE); let sun = &**head == "sun"; let k = num!("strength", if sun { 3.0 } else { 5.0 }); let z = word!("size"); let s = self.st.sky.get_or_insert_with(|| Sky { top: ZERO, side: ZERO, below: ZERO, ..Sky::default() });
                if sun { s.sun = Some((a.vec(v3(1.0, 1.0, 1.0)).norm(), c * k, z.map_or(1.5, |z| z.at(0, 1.5)).clamp(0.1, 90.0))) } else { s.panels.push(Panel { dir: a.vec(v3(0.0, 1.0, 0.0)).norm(), w: z.as_ref().map_or(0.5, |z| z.at(0, 0.5)), h: z.as_ref().map_or(0.5, |z| z.at(1, z.at(0, 0.5))), color: c * k }) } return Ok(()) }
            "repeat" => { let n = a.at(0, 1.0).floor().clamp(0.0, 1e5) as usize; let Some(b) = body else { return self.cx.no("repeat needs what to repeat between { and }".into()) }; let name = words.iter().find(|x| &*x.0 == "as").and_then(|x| x.1.first()).and_then(|e| if let Ex::Var(w) = e { Some(w.clone()) } else { None }).unwrap_or("i".into()); let own = self.matter(&words.iter().filter(|x| &*x.0 != "as").cloned().collect::<Vec<_>>(), a.m.clone(), mat)?; let at = self.place(words, m)?; let k = self.cx.env.len(); self.cx.env.push((name, Val::N(0.0))); let b = b.clone(); for i in 0..n { self.cx.env[k].1 = Val::N(i as f32); self.sub((line as u64) << 32 | i as u64, &b, &at, own.clone())? } self.cx.env.truncate(k); return Ok(()) }
            "sheet" => { if !self.boards.is_empty() { return self.cx.no("the sheet line goes before the boards".into()) } let d = Sheet::default(); let z = word!("size"); let mm = |x: f32| flat::snap(x as f64); let s = Sheet { t: mm(a.at(0, 3.0)), w: z.as_ref().map_or(d.w, |z| mm(z.at(0, 600.0))), h: z.as_ref().map_or(d.h, |z| mm(z.at(1, z.at(0, 400.0)))), kerf: mm(num!("kerf", d.kerf as f32)).max(0.0), tabs: mm(num!("tabs", 0.0)).max(0.0), margin: mm(num!("margin", d.margin as f32)).max(0.0), play: mm(num!("play", 0.0)), apart: num!("apart", 0.0) as f64, laid: num!("laid", 0.0) as f64 }; if !(0.05..=200.0).contains(&s.t) { return self.cx.no("a sheet is between 0.05 and 200 mm thick: sheet 3 is plywood of 3 mm".into()) } if z.is_some() && (s.w < 1.0 || s.h < 1.0) || s.w > 1e5 || s.h > 1e5 { return self.cx.no("this sheet has no size: sheet 3 size 600 400".into()) } if s.play.abs() > s.t { return self.cx.no("play is the room around a tab, like 0.1".into()) } self.st.sheet = Some(s); return Ok(()) }
            _ => {}
        }
        let own = self.matter(words, a.m.clone(), mat)?; let at = self.place(words, m)?;
        match &**head { "hole" | "engrave" | "add" => return self.mark(head, &a, words, &at), "case" | "board" => return self.wood(head, &a, words, body, line, m, &at, own), _ => {} }
        if &**head == "group" { let Some(b) = body else { return self.cx.no("group needs something between { and }".into()) }; let b = b.clone(); return self.sub((line as u64) << 32, &b, &at, own) }
        if &**head == "melt" { let Some(b) = body else { return self.cx.no("melt needs shapes between { and }".into()) }; let b = b.clone(); return self.clay(&a, words, &b, line, &at, own) }
        if &**head == "grass" { return self.lawn(&a, words, line, &at, own) }
        if &**head == "light" { // a panel that gives light, facing where it looks
            let z = word!("size"); let (w, h) = (z.as_ref().map_or(1.0, |z| z.at(0, 1.0)), z.as_ref().map_or(1.0, |z| z.at(1, z.at(0, 1.0)))); let c = word!("color").and_then(|x| x.c.first().copied()).or(a.c.first().copied()).unwrap_or(ONE); let p = if a.n.len() >= 3 { a.vec(ZERO) } else { word!("at").map_or(v3(0.0, 4.0, 0.0), |x| x.vec(ZERO)) }; let l = word!("look").map_or(ZERO, |x| x.vec(ZERO)); let d = (l - p).norm(); let r = if d.y.abs() > 0.999 { v3(1.0, 0.0, 0.0) } else { d.cross(v3(0.0, 1.0, 0.0)).norm() }; let u = r.cross(d); let y = -d; let q = M34([[r.x * w, -y.x * -1.0, -u.x * h, p.x], [r.y * w, y.y, -u.y * h, p.y], [r.z * w, y.z, -u.z * h, p.z]]); let mut q = q; q.0[0][1] = d.x; q.0[1][1] = d.y; q.0[2][1] = d.z; for i in 0..3 { q.0[i][2] = -u[i] * h }
            if q.det() < 0.0 { for i in 0..3 { q.0[i][0] = -q.0[i][0] } } let i = self.mk.get("light".into(), |_| Ok(crate::geom::plane(1.0, 1.0)))?; let key = self.key(line); let mt = Mat { glow: c * num!("strength", 20.0), color: c, ..Mat::default() }; self.st.things.push(Thing { shape: i, mat: mt, m: m.mul(&q), line, hidden: has("hidden").is_some() || !has("top").is_some(), grain: ONE, key }); return Ok(()) }
        let mut a = a; if &**head == "floor" && a.n.is_empty() && (self.wide || !self.boards.is_empty()) { a.n.push(20000.0) } let said = words.iter().map(|x| self.nums(&x.1).map(|n| (x.0.clone(), (n.n, n.s)))).collect::<Res<Vec<_>>>()?; let (shape, extra) = crate::forms::make(self.mk, &self.cx, head, &a.n, &a.s, &|w| Ok(said.iter().find(|x| *x.0 == *w).map(|x| x.1.clone())), line)?; let Some(i) = shape else { let mut l: Vec<&str> = HEADS.iter().chain(&FLAT).copied().collect(); let own: Vec<Rc<str>> = self.cx.shapes.keys().cloned().collect(); l.extend(own.iter().map(|x| &**x)); return self.cx.no(format!("I do not know {head}{}", near(head, l.into_iter()))) };
        let mut at = at.mul(&extra); if has("sit").is_some() { let b = self.mk.shapes.bounds[i].through(&at); let base = match has("at") { Some(x) => m.point(self.nums(&x.1)?.vec(ZERO)).y, None => m.point(ZERO).y }; at = M34::mov(v3(0.0, base - b.lo.y, 0.0)).mul(&at) }
        if self.melt.is_some() { let mt = own.clone().unwrap_or_default(); let b = self.mk.shapes.bounds[i].through(&at); let cut = has("cut").is_some(); if cut || has("hard").is_none() && (self.all || crate::melt::soft(&mt) || self.like.as_ref().is_some_and(|m| **m == *mt)) { if let Some(f) = crate::forms::field(head, &a.n, &|w| said.iter().find(|x| *x.0 == *w).map(|x| x.1.0.clone())) { let at = if &**head == "ball" { at.mul(&extra.inv()) } else if matches!(f, crate::melt::Field::Box(..)) { at.mul(&extra.inv()) } else { at }; let k = (0..3).map(|c| v3(at.0[0][c], at.0[1][c], at.0[2][c]).len()).fold(f32::MAX, f32::min); self.melt.as_mut().unwrap().0.push(crate::melt::Part { f, inv: at.inv(), k, bounds: b, mat: match &self.like { Some(m) if self.cast && !crate::melt::hairy(m) => m.clone(), _ => mt }, cut }); return Ok(()) } if cut { return self.cx.no(format!("{head} cannot cut: ball, box, cylinder, cone, capsule, tube, torus and lathe can")) } } let r = (b.hi - b.lo) * 0.5; self.melt.as_mut().unwrap().1.push((b.mid(), r.x.max(r.y).max(r.z))) }
        let key = self.key(line); self.st.things.push(Thing { shape: i, mat: own.map_or(Mat::default(), |m| *m), m: at, line, hidden: has("hidden").is_some(), grain: v3(extra.0[0][0], extra.0[1][1], extra.0[2][2]), key }); Ok(())
    }
    /// Shapes that become one: melt 0.05 { ... }, with hair when it says fur 0.06.
    fn clay(&mut self, a: &Nums, words: &[(Rc<str>, Vec<Ex>)], b: &[St], line: u32, at: &M34, own: Option<Rc<Mat>>) -> Res<()> {
        let one = |s: &Self, w: &str, d: f32| -> Res<f32> { match words.iter().find(|x| &*x.0 == w) { Some(x) => Ok(s.nums(&x.1)?.at(0, d)), None => Ok(if w == "fur" || w == "scales" { 0.0 } else { d }) } }; let plate = one(self, "scales", 0.08)?; let (k, long, fine, many) = (a.at(0, 0.06).clamp(0.0, 10.0), one(self, "fur", 0.06)?, one(self, "fine", 80.0)?.clamp(16.0, 200.0), one(self, "strands", 1.0)?.clamp(0.1, 4.0));
        let all = std::mem::replace(&mut self.all, words.iter().any(|x| &*x.0 == "all")); let like = std::mem::replace(&mut self.like, own.clone()); let cast = std::mem::replace(&mut self.cast, long > 0.0 || plate > 0.0); let was = self.melt.replace((vec![], vec![])); let from = self.st.things.len(); let r = self.sub((line as u64) << 32, b, &M34::ID, own); let (parts, bare) = std::mem::replace(&mut self.melt, was).unwrap(); self.all = all; self.like = like; self.cast = cast; r?; for t in &mut self.st.things[from..] { t.m = at.mul(&t.m) } if parts.iter().all(|p| p.cut) { return Ok(()) }
        let mut id = String::from("melt"); for p in &parts { id += &format!("{:?}{:?}{:?}{}", p.f, p.inv.0, crate::melt::matters(&parts).iter().position(|m| **m == *p.mat), p.cut) } id += &format!("{k} {fine} "); let mats = crate::melt::matters(&parts);
        let skins = self.mk.grow(id.clone(), |_| crate::melt::melt(&parts, k, fine))?;
        for &(i, s) in skins.iter() { let mut mt = *mats[i]; if long > 0.0 && crate::melt::hairy(&mt) { mt.color = mt.color * 0.55; mt.pat = match mt.pat { Pattern::Noise(c, a, b) => Pattern::Noise(c * 0.55, a, b), Pattern::Lines(c, a, b) => Pattern::Lines(c * 0.55, a, b), p => p }; mt.coat = 0.0; } let key = self.key(line); self.st.things.push(Thing { shape: s, mat: mt, m: *at, line, hidden: false, grain: ONE, key }) }
        if plate > 0.0 { let fid = format!("{id}scales {plate} {bare:?} {:?}", mats.iter().map(|m| m.coat > 0.0 || m.metal >= 0.5).collect::<Vec<_>>()); let set = self.mk.grow(fid, |mk| { let area: f32 = skins.iter().map(|&(_, s)| mk.meshes[s].area()).sum(); let size = plate.max((area / 30000.0).sqrt()); let mut v = vec![]; for &(i, s) in skins.iter() { if mats[i].coat <= 0.0 && mats[i].metal < 0.5 { continue } for (q, m) in crate::melt::scales(&mk.meshes[s], size, 3, &bare, i as u64 + 7).into_iter().enumerate() { v.push((i * 3 + q, m)) } } v })?;
            for &(i, s) in set.iter() { let mut mt = *mats[i / 3]; let c = [0.82, 1.0, 1.16][i % 3]; let f = |x: V3| (x * c).map(|x| x.min(0.97)); mt.color = f(mt.color); mt.pat = match mt.pat { Pattern::Noise(q, a, _) => Pattern::Noise(f(q), a, 0.0), Pattern::Lines(q, a, b) => Pattern::Lines(f(q), a, b), p => p }; let key = self.key(line); self.st.things.push(Thing { shape: s, mat: mt, m: *at, line, hidden: false, grain: ONE, key }) } }
        if long > 0.0 { let fid = format!("{id}fur {long} {many} {bare:?} {:?}", mats.iter().map(|m| crate::melt::hairy(m)).collect::<Vec<_>>()); let hair = self.mk.grow(fid, |mk| { let area: f32 = skins.iter().map(|&(_, s)| mk.meshes[s].area()).sum(); let step = (area / (42000.0 * many)).sqrt().max(long * 0.05); let mut v = vec![]; for &(i, s) in skins.iter() { if !crate::melt::hairy(&mats[i]) { continue } let h = crate::melt::fur(&mk.meshes[s], long, step, 3, &bare, i as u64 + 7); for (q, m) in h.into_iter().enumerate() { v.push((i * 3 + q, m)) } } v })?;
            for &(i, s) in hair.iter() { let mut mt = *mats[i / 3]; let c = [0.8, 1.0, 1.22][i % 3]; let f = |x: V3| (x * c).map(|x| x.min(0.97)); mt.color = f(mt.color); mt.pat = match mt.pat { Pattern::Noise(q, a, _) => Pattern::Noise(f(q), a, 0.0), Pattern::Lines(q, a, b) => Pattern::Lines(f(q), a, b), p => p }; mt.rough = 0.75; mt.coat = 0.0; mt.velvet = 0.25; let key = self.key(line); self.st.things.push(Thing { shape: s, mat: mt, m: *at, line, hidden: false, grain: ONE, key }) } }
        Ok(())
    }
    /// Blades on the ground: grass 6 4 0.12, how wide, how deep, how long.
    fn lawn(&mut self, a: &Nums, words: &[(Rc<str>, Vec<Ex>)], line: u32, at: &M34, own: Option<Rc<Mat>>) -> Res<()> {
        let (w, d, long) = (a.at(0, 4.0).clamp(0.01, 1e4), a.at(1, a.at(0, 4.0)).clamp(0.01, 1e4), a.at(2, 0.1).max(1e-4)); let many = match words.iter().find(|x| &*x.0 == "strands") { Some(x) => self.nums(&x.1)?.at(0, 1.0).clamp(0.1, 4.0), None => 1.0 }; let mt = own.unwrap_or_default(); let id = format!("grass {w} {d} {long} {many}");
        let set = self.mk.grow(id, |_| { let mut m = crate::geom::Mesh::default(); let n = 24usize; let up = v3(0.0, 1.0, 0.0); for j in 0..=n { for i in 0..=n { m.vert(v3((i as f32 / n as f32 - 0.5) * w, 0.0, (j as f32 / n as f32 - 0.5) * d), up); } } for j in 0..n as u32 { for i in 0..n as u32 { let k = n as u32 + 1; let v = j * k + i; let c = v3((i as f32 + 0.5) / n as f32 * 2.0 - 1.0, 0.0, (j as f32 + 0.5) / n as f32 * 2.0 - 1.0); if c.x * c.x + c.z * c.z > 1.0 { continue } m.tri.push([v, v + k, v + k + 1]); m.tri.push([v, v + k + 1, v + 1]) } }
            let step = (w * d * 0.785 / (42000.0 * many)).sqrt(); crate::melt::fur(&m, long, step, 3, &[], 77).into_iter().enumerate().collect() })?;
        for &(q, s) in set.iter() { let mut mt = *mt; let c = [0.75, 1.0, 1.3][q % 3]; mt.color = (mt.color * c).map(|x| x.min(0.97)); mt.pat = match mt.pat { Pattern::Noise(q, a, _) => Pattern::Noise((q * c).map(|x| x.min(0.97)), a, 0.0), p => p }; let key = self.key(line); self.st.things.push(Thing { shape: s, mat: mt, m: *at, line, hidden: false, grain: ONE, key }) } Ok(())
    }
    /// The outline that a hole, an engraving or a board asks for, in millimetres.
    fn outline(&self, head: &str, a: &Nums, words: &[(Rc<str>, Vec<Ex>)]) -> Res<Vec<flat::Part>> {
        let one = |w: &str| -> Res<Option<f32>> { match words.iter().find(|x| &*x.0 == w) { Some(x) => Ok(self.nums(&x.1)?.n.first().copied()), None => Ok(None) } }; let mm = |x: f32| flat::snap(x as f64); let bad = |x: f32| !(x > 0.0 && x < 1e5);
        if let Some(s) = a.s.first() { crate::forms::flat_text(s, one("height")?.or(a.n.first().copied()), one("spacing")?.unwrap_or(0.0)).map_err(|e| format!("line {}: {e}", self.cx.line)) } else if a.n.is_empty() { self.cx.no(format!("{head} needs its size in millimetres, like {head} {}", if head == "board" { "300 200" } else { "20" })) } else if a.n.iter().any(|x| bad(*x)) { self.cx.no(format!("{head} has a size of zero or less")) }
        else if a.n.len() == 1 { Ok(vec![flat::disc(mm(a.n[0]))]) } else { Ok(vec![flat::slab(mm(a.n[0]), mm(a.n[1]), mm(one("round")?.unwrap_or(0.0).max(0.0)))]) }
    }
    fn mark(&mut self, head: &str, a: &Nums, words: &[(Rc<str>, Vec<Ex>)], at: &M34) -> Res<()> {
        let p = self.outline(head, a, words)?; let Some((sides, on)) = &mut self.flat else { return self.cx.no(format!("{head} goes between the {{ }} of a board: board 200 100 {{ {head} 10 }}")) }; let Some(side) = sides.get_mut(*on) else { return self.cx.no(format!("say on which side: front {{ {head} 10 }}")) };
        let rings: Vec<Vec<flat::P>> = p.iter().flatten().map(|r| r.iter().map(|q| { let q = at.point(v3(q[0] as f32, q[1] as f32, 0.0)); [q.x as f64, q.y as f64] }).collect()).collect(); let v = flat::tidy(rings); if side.1.len() + side.2.len() + side.3.len() > 4000 { return self.cx.no("more than 4000 holes and marks on one board".into()) } match head { "hole" => side.1.extend(v), "engrave" => side.2.extend(v), _ => side.3.extend(v) } Ok(())
    }
    /// Boards: one, or the sides of a case.
    #[allow(clippy::too_many_arguments)]
    fn wood(&mut self, head: &str, a: &Nums, words: &[(Rc<str>, Vec<Ex>)], body: Option<&Rc<Vec<St>>>, line: u32, m: &M34, at: &M34, own: Option<Rc<Mat>>) -> Res<()> {
        let has = |w: &str| words.iter().find(|x| &*x.0 == w); let sh = *self.st.sheet.get_or_insert_with(Sheet::default); let t = sh.t; let col = |i: usize| v3(at.0[0][i], at.0[1][i], at.0[2][i]); if (0..3).any(|i| (col(i).len() - 1.0).abs() > 1e-3) || at.det() < 0.0 { return self.cx.no("a board is cut at its real size: give the size in millimetres and leave scale out".into()) } if self.boards.len() > 600 { return self.cx.no("more than 600 boards".into()) }
        let frame = |x: [f64; 3], y: [f64; 3], z: [f64; 3], o: [f64; 3]| M34([[x[0] as f32, y[0] as f32, z[0] as f32, o[0] as f32], [x[1] as f32, y[1] as f32, z[1] as f32, o[1] as f32], [x[2] as f32, y[2] as f32, z[2] as f32, o[2] as f32]]);
        let (px, nx, py, ny, pz, nz) = ([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]); let mm = |x: f32| flat::snap(x as f64); let mut set: Vec<(&'static str, Vec<flat::Part>, M34, bool)> = vec![];
        if head == "board" { let p = self.outline(head, a, words)?; let lie = if has("flat").is_some() { frame(px, nz, py, [0.0; 3]) } else { M34::ID }; set.push(("board", p, lie, has("loose").is_some())) } else {
            if a.n.len() < 3 { return self.cx.no("case needs its width, its height and its depth: case 300 200 120".into()) } let (mut w, mut h, mut d) = (mm(a.n[0]), mm(a.n[1]), mm(a.n[2])); let (open, lid) = (has("open").is_some(), has("lid")); if has("inside").is_some() { w += 2.0 * t; d += 2.0 * t; h += if open { t } else { 2.0 * t } } if w <= 3.0 * t || h <= 3.0 * t || d <= 3.0 * t || w.max(h).max(d) > 1e5 { return self.cx.no(format!("a case of {w} by {h} by {d} is too small for a sheet of {t} mm")) }
            let one = |w: f64, h: f64| vec![flat::rect(-w * 0.5, -h * 0.5, w * 0.5, h * 0.5)]; let loose = has("loose").is_some(); let tall = if lid.is_some() { h - t } else { h }; let low = (tall - h) * 0.5; let (x, y, z) = ((w - t) * 0.5, (tall - t) * 0.5, (d - t) * 0.5);
            set.push(("front", one(w, tall), frame(px, py, pz, [0.0, low, z]), loose)); set.push(("back", one(w, tall), frame(nx, py, nz, [0.0, low, -z]), loose)); set.push(("left", one(d, tall), frame(pz, py, nx, [-x, low, 0.0]), loose)); set.push(("right", one(d, tall), frame(nz, py, px, [x, low, 0.0]), loose)); set.push(("bottom", one(w, d), frame(px, pz, ny, [0.0, low - y, 0.0]), loose));
            if let Some(l) = lid { let up = self.nums(&l.1)?.at(0, 0.0) as f64; set.push(("top", one(w, d), frame(px, nz, py, [0.0, (h - t) * 0.5 + up, 0.0]), true)); let g = 2.0 * t + 0.6; if w - g > t && d - g > t { set.push(("under", one(w - g, d - g), frame(px, nz, py, [0.0, (h - t) * 0.5 - t + up, 0.0]), true)) } } else if !open { set.push(("top", one(w, d), frame(px, nz, py, [0.0, y, 0.0]), loose)) }
            if let Some(c) = has("cells") { let c = self.nums(&c.1)?; let (nx_, nz_) = (c.at(0, 2.0).floor().clamp(1.0, 60.0) as usize, c.at(1, 1.0).floor().clamp(1.0, 60.0) as usize); let up = if lid.is_some() { t } else { 0.0 }; let inner = tall - if open || lid.is_some() { t } else { 2.0 * t } - up; let cy = low + (-tall * 0.5 + t) + inner * 0.5; for i in 1..nx_ { set.push(("wall", one(d - 2.0 * t, inner), frame(nz, py, px, [flat::snap(-w * 0.5 + t + (w - 2.0 * t) * i as f64 / nx_ as f64), cy, 0.0]), loose)) } for i in 1..nz_ { set.push(("wall", one(w - 2.0 * t, inner), frame(px, py, pz, [0.0, cy, flat::snap(-d * 0.5 + t + (d - 2.0 * t) * i as f64 / nz_ as f64)]), loose)) } }
        }
        if self.flat.is_some() { return self.cx.no(format!("{head} cannot go inside another board")) } let mut marks: Vec<Side> = set.iter().map(|s| (s.0, vec![], vec![], vec![])).collect();
        if let Some(b) = body { self.flat = Some((marks, if head == "board" { 0 } else { usize::MAX })); let b = b.clone(); let r = self.sub((line as u64) << 32, &b, &M34::ID, None); marks = self.flat.take().unwrap().0; r? }
        let mut at = *at; if has("sit").is_some() { let lo = set.iter().flat_map(|s| { let m = at.mul(&s.2); let (lo, hi) = flat::bounds(&s.1); [(lo[0], lo[1]), (lo[0], hi[1]), (hi[0], lo[1]), (hi[0], hi[1])].into_iter().flat_map(move |c| [-0.5, 0.5].map(|z| m.point(v3(c.0 as f32, c.1 as f32, (z * t) as f32)).y)) }).fold(f32::MAX, f32::min); let base = match has("at") { Some(x) => m.point(self.nums(&x.1)?.vec(ZERO)).y, None => m.point(ZERO).y }; at = M34::mov(v3(0.0, base - lo, 0.0)).mul(&at) }
        let vents = marks.iter().find(|x| x.0 == "top").map(|x| x.1.clone()).unwrap_or_default(); for (s, mut k) in set.into_iter().zip(marks) { if s.0 == "under" { k.1 = vents.clone() } let key = self.key(line); let parts = flat::less(&if k.3.is_empty() { s.1 } else { flat::plus(&s.1, &k.3) }, &k.1); if parts.is_empty() { return self.cx.no(format!("the holes leave nothing of this {}", s.0)) } self.boards.push(Board { parts, marks: k.2, m: at.mul(&s.2), loose: s.3, hidden: has("hidden").is_some(), line, key, mat: own.as_ref().map(|m| **m) }) } Ok(())
    }
}

fn was_side(w: &str) -> bool { ["front", "back", "left", "right", "top", "bottom"].contains(&w) }

#[cfg(test)]
mod tests {
    use super::*;
    fn at(s: &str, t: f32) -> Res<Stage> { play(&parse(s)?, t, &mut Maker::default()) }
    #[test]
    fn numbers_and_places() {
        let s = at("s = 2 + 1 # three\nbox s 1 s*2 at 1 -2 s-1 turn 0 90 0 metal #ff0000 rough .1\nrepeat 3 as k { ball .5 at k*2 0 0 }", 0.0).unwrap(); assert_eq!(s.things.len(), 4);
        let p = s.things[0].m.point(v3(0.5, 0.0, 0.0)); assert!((p - v3(1.0, -2.0, 0.5)).len() < 1e-4, "{p:?}"); assert_eq!(s.things[0].mat.metal, 1.0); assert_eq!(s.things[0].mat.rough, 0.1); assert!((s.things[3].m.point(ZERO).x - 4.0).abs() < 1e-5);
    }
    #[test]
    fn shapes_of_ones_own() {
        let s = at("gold = metal #f3b52c\nshape post h c { cylinder .1 h at 0 h/2 0 as c\n ball .2 at 0 h 0 }\ngroup at 5 0 0 { post 3 gold at 0 0 1 }\nif t > 1 { ball 1 } else { box 1 1 1\n box 2 2 2 }", 0.5).unwrap();
        assert_eq!(s.things.len(), 4); assert!((s.things[1].m.point(ZERO) - v3(5.0, 3.0, 1.0)).len() < 1e-5); assert_eq!(s.things[0].mat.metal, 1.0); assert_eq!(at("if t > 1 { ball 1 } else { box 1 1 1 }", 2.0).unwrap().things.len(), 1);
    }
    #[test]
    fn mistakes_are_explained() {
        for (s, want) in [("bxo 1 1 1", "line 1: I do not know bxo. Did you mean box?"), ("ball 1\nbox 1 1 1 at 0 hieght 0", "line 2: I do not know hieght. Did you mean height?"), ("ball 1/0", "divided by zero"), ("group { ball 1", "never closed"), ("x = sinn(2)", "there is no sinn(). Did you mean sin?"), ("box = 3", "already means something"), ("text \"hello", "never closed"), ("shape a { a }\na", "too many times"), ("ball -1", "size of zero or less")] { let e = at(s, 0.0).unwrap_err(); assert!(e.contains(want), "{s}: {e}") }
    }
    #[test]
    fn motion() { let s = "seconds 4\nball 1 at ease(t,0,2)*10 drop(t,0,1) T"; let p = |t| at(s, t).unwrap().things[0].m.point(ZERO); assert!((p(0.0) - v3(0.0, 1.0, 0.0)).len() < 1e-5, "{:?}", p(0.0)); assert!((p(1.0) - v3(5.0, 0.0, 0.25)).len() < 1e-3, "{:?}", p(1.0)); assert!((p(4.0) - v3(10.0, 0.0, 1.0)).len() < 1e-3); }
    #[test]
    fn letters_and_pixels() { let s = at("text \"PYTH\" height 2 depth .5 at 0 1 0\npixels { \"# #\"\n\" # \"\n\"#\" { box .9 .9 .9 } }", 0.0).unwrap(); assert_eq!(s.things.len(), 4); let b = { let mut m = Maker::default(); let s = play(&parse("text \"H\" height 2 depth .5 at 0 1 0").unwrap(), 0.0, &mut m).unwrap(); m.shapes.bounds[s.things[0].shape].through(&s.things[0].m) }; assert!((b.lo.y - 1.0).abs() < 0.02 && (b.hi.y - 3.0).abs() < 0.02 && (b.lo.x + b.hi.x).abs() < 1e-3, "{b:?}"); }
}
