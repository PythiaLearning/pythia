//! The box a .docx, an .odt or an .epub comes in: what is in it, and one thing out of it at a time.
use crate::Clock;
pub struct Zip<'a> { b: &'a [u8], pub list: Vec<(String, usize, usize, usize, u16)>, clock: &'a Clock, /** some of it is locked */ pub locked: bool }
fn le(b: &[u8], p: usize, n: usize) -> usize { b.get(p..p + n).map_or(0, |x| x.iter().rev().fold(0, |v, c| v << 8 | *c as usize)) }
impl<'a> Zip<'a> {
    pub fn open(b: &'a [u8], clock: &'a Clock) -> Option<Zip<'a>> {
        let from = b.len().saturating_sub(70_000); let e = from + b[from..].windows(4).rposition(|w| w == b"PK\x05\x06")?; let (n, mut p) = (le(b, e + 10, 2), le(b, e + 16, 4)); let mut z = Zip { b, list: vec![], clock, locked: false };
        for _ in 0..n { if b.get(p..p + 4) != Some(b"PK\x01\x02") { break } z.locked |= le(b, p + 8, 2) & 1 == 1; let (l, x, c) = (le(b, p + 28, 2), le(b, p + 30, 2), le(b, p + 32, 2)); z.list.push((String::from_utf8_lossy(b.get(p + 46..p + 46 + l)?).replace('\\', "/"), le(b, p + 42, 4), le(b, p + 20, 4), le(b, p + 24, 4), le(b, p + 10, 2) as u16)); p += 46 + l + x + c }
        (!z.list.is_empty()).then_some(z)
    }
    pub fn has(&self, name: &str) -> bool { self.list.iter().any(|e| e.0 == name) }
    pub fn get(&self, name: &str) -> Option<Vec<u8>> {
        let e = self.list.iter().find(|e| e.0 == name).or_else(|| self.list.iter().find(|e| e.0.eq_ignore_ascii_case(name)))?; let p = e.1; if self.b.get(p..p + 4) != Some(b"PK\x03\x04") { return None }
        let s = p + 30 + le(self.b, p + 26, 2) + le(self.b, p + 28, 2); let raw = self.b.get(s..s.checked_add(e.2)?)?; let v = match e.4 { 0 => raw.to_vec(), 8 => { let most = self.clock.room(); match miniz_oxide::inflate::decompress_to_vec_with_limit(raw, most) { Ok(v) => v, Err(e) => e.output } } _ => return None }; self.clock.spend(v.len()); Some(v)
    }
    pub fn text(&self, name: &str) -> Option<String> { self.get(name).map(|b| crate::text::decode(&b)) }
}
