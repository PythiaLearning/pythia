//! The .pdf files that open without a password but are locked all the same, most often against printing or copying:
//! their key is made from an empty password, and any reader opens them. One that asks for a password stays shut.
use crate::pdf::{Dict, Obj};
use sha2::{Digest, Sha256, Sha384, Sha512};

#[derive(Clone, Copy, PartialEq)] enum How { Plain, Rc4, Aes }
pub struct Lock { key: Vec<u8>, texts: How, data: How, /** the newest kind has one key for everything */ one: bool }

const PAD: [u8; 32] = [0x28, 0xBF, 0x4E, 0x5E, 0x4E, 0x75, 0x8A, 0x41, 0x64, 0x00, 0x4E, 0x56, 0xFF, 0xFA, 0x01, 0x08, 0x2E, 0x2E, 0x00, 0xB6, 0xD0, 0x68, 0x3E, 0x80, 0x2F, 0x0C, 0xA9, 0xFE, 0x64, 0x53, 0x69, 0x7A];
impl Lock {
    /// None when a password is needed, or when it is locked in a way nobody described.
    pub fn open(d: &Dict, id: &[u8], get: impl Fn(&Obj) -> Obj) -> Option<Lock> {
        let n = |k: &str, e: i64| d.get(k).and_then(|o| o.num()).map_or(e, |x| x as i64); let s = |k: &str| match d.get(k) { Some(Obj::Str(s)) => s.to_vec(), _ => vec![] };
        if d.get("Filter").and_then(|o| o.name()).map_or(false, |f| f != "Standard") { return None }
        let (v, r, o, u) = (n("V", 0), n("R", 2), s("O"), s("U")); let len = (n("Length", 40).clamp(40, 256) / 8) as usize; let bare = !matches!(d.get("EncryptMetadata"), Some(Obj::Bool(false)));
        let how = |k: &str| { // the filter that StmF or StrF names
            let f = d.get(k).and_then(|o| o.name()).unwrap_or("Identity").to_string(); if f == "Identity" { return Some((How::Plain, None)) } let cf = get(d.get("CF")?); let c = get(cf.dict()?.get(&*f)?); let c = c.dict()?;
            Some(match c.get("CFM").and_then(|o| o.name()) { Some("V2") => (How::Rc4, c.get("Length").and_then(|o| o.num())), Some("AESV2") => (How::Aes, Some(16.0)), Some("AESV3") => (How::Aes, Some(32.0)), _ => (How::Plain, None) })
        };
        let (texts, data, len) = if v >= 4 { let (a, b) = (how("StrF")?, how("StmF")?); (a.0, b.0, if v == 4 { 16 } else { 32 }) } else if v == 1 { (How::Rc4, How::Rc4, 5) } else { (How::Rc4, How::Rc4, len) };
        if v >= 5 {
            let u = u.get(..48)?; let ue = s("UE"); let h = |salt: &[u8]| if r >= 6 { newest(salt) } else { Sha256::digest(salt).to_vec() };
            if h(&u[32..40]) != u[..32] { return None } let mut k = Aes::new(&h(&u[40..48])).cbc(&[0; 16], ue.get(..32)?); k.truncate(32); return Some(Lock { key: k, texts, data, one: true })
        }
        let mut m = PAD.to_vec(); m.extend(o.get(..32)?); m.extend((n("P", 0) as i32).to_le_bytes()); m.extend(id); if r >= 4 && !bare { m.extend([0xff; 4]) }
        let mut k = md5(&m); if r >= 3 { for _ in 0..50 { k = md5(&k[..len.min(16)]) } } let key = k[..len.min(16)].to_vec();
        // the file says what the right key gives
        let good = if r >= 3 { let mut m = PAD.to_vec(); m.extend(id); let mut x = rc4(&key, &md5(&m)); for i in 1..20u8 { let k: Vec<u8> = key.iter().map(|b| b ^ i).collect(); x = rc4(&k, &x) } u.get(..16)? == &x[..] } else { u.get(..32)? == &rc4(&key, &PAD)[..] };
        good.then_some(Lock { key, texts, data, one: false })
    }
    pub fn text(&self, s: &[u8], id: (u32, u16)) -> Vec<u8> { self.undo(self.texts, s, id) }
    pub fn data(&self, s: &[u8], id: (u32, u16)) -> Vec<u8> { self.undo(self.data, s, id) }
    fn undo(&self, how: How, s: &[u8], (n, g): (u32, u16)) -> Vec<u8> {
        let key = if self.one { self.key.clone() } else { let mut m = self.key.clone(); m.extend(&n.to_le_bytes()[..3]); m.extend(g.to_le_bytes()); if how == How::Aes { m.extend(b"sAlT") } md5(&m)[..(self.key.len() + 5).min(16)].to_vec() };
        match how {
            How::Plain => s.to_vec(), How::Rc4 => rc4(&key, s),
            How::Aes => { if s.len() < 32 { return vec![] } let mut o = Aes::new(&key).cbc(s[..16].try_into().unwrap(), &s[16..]); if let Some(&p) = o.last() { if (1..=16).contains(&p) { o.truncate(o.len() - p as usize) } } o }
        }
    }
}

fn rc4(key: &[u8], s: &[u8]) -> Vec<u8> {
    let mut t: Vec<u8> = (0..=255).collect(); let mut j = 0u8; for i in 0..256 { j = j.wrapping_add(t[i]).wrapping_add(key[i % key.len()]); t.swap(i, j as usize) }
    let (mut i, mut j) = (0u8, 0u8); s.iter().map(|c| { i = i.wrapping_add(1); j = j.wrapping_add(t[i as usize]); t.swap(i as usize, j as usize); c ^ t[t[i as usize].wrapping_add(t[j as usize]) as usize] }).collect()
}
pub fn md5(s: &[u8]) -> [u8; 16] {
    const R: [[u32; 4]; 4] = [[7, 12, 17, 22], [5, 9, 14, 20], [4, 11, 16, 23], [6, 10, 15, 21]]; let k: Vec<u32> = (0..64).map(|i| ((i as f64 + 1.0).sin().abs() * 4294967296.0) as u32).collect();
    let mut m = s.to_vec(); m.push(0x80); while m.len() % 64 != 56 { m.push(0) } m.extend((s.len() as u64 * 8).to_le_bytes()); let mut h = [0x67452301u32, 0xefcdab89, 0x98badcfe, 0x10325476];
    for b in m.chunks_exact(64) {
        let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect(); let [mut a, mut b, mut c, mut d] = h;
        for i in 0..64 {
            let (f, g) = match i / 16 { 0 => (b & c | !b & d, i), 1 => (d & b | !d & c, (5 * i + 1) % 16), 2 => (b ^ c ^ d, (3 * i + 5) % 16), _ => (c ^ (b | !d), 7 * i % 16) };
            let x = a.wrapping_add(f).wrapping_add(k[i]).wrapping_add(w[g]); a = d; d = c; c = b; b = b.wrapping_add(x.rotate_left(R[i / 16][i % 4]));
        }
        for (h, x) in h.iter_mut().zip([a, b, c, d]) { *h = h.wrapping_add(x) }
    }
    let mut o = [0; 16]; for (i, x) in h.iter().enumerate() { o[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes()) } o
}
/// The hash of the newest kind of lock, for an empty password: rounds of AES and of three sizes of SHA-2.
fn newest(salt: &[u8]) -> Vec<u8> {
    let mut k = Sha256::digest(salt).to_vec(); let mut i = 0;
    loop {
        let e = Aes::new(&k[..16]).cbc_on(k[16..32].try_into().unwrap(), &k.repeat(64)); let n = e[..16].iter().map(|b| *b as u32).sum::<u32>() % 3;
        k = match n { 0 => Sha256::digest(&e).to_vec(), 1 => Sha384::digest(&e).to_vec(), _ => Sha512::digest(&e).to_vec() }; i += 1; if i >= 64 && *e.last().unwrap() as i32 <= i - 32 { break }
    }
    k.truncate(32); k
}

/// AES as its standard writes it, a byte at a time: a document is a few megabytes at most.
struct Aes { w: Vec<[u8; 16]>, s: [u8; 256], inv: [u8; 256] }
fn x2(a: u8) -> u8 { a << 1 ^ if a & 0x80 != 0 { 0x1b } else { 0 } }
fn times(mut a: u8, mut b: u8) -> u8 { let mut o = 0; while b > 0 { if b & 1 == 1 { o ^= a } a = x2(a); b >>= 1 } o }
impl Aes {
    fn new(key: &[u8]) -> Aes {
        let (mut s, mut inv) = ([0u8; 256], [0u8; 256]); let (mut p, mut q) = (1u8, 1u8); // p goes through every byte, q is its inverse
        loop { p = p ^ x2(p); q ^= q << 1; q ^= q << 2; q ^= q << 4; if q & 0x80 != 0 { q ^= 9 } s[p as usize] = q ^ q.rotate_left(1) ^ q.rotate_left(2) ^ q.rotate_left(3) ^ q.rotate_left(4) ^ 0x63; if p == 1 { break } } s[0] = 0x63; for i in 0..256 { inv[s[i] as usize] = i as u8 }
        let n = key.len() / 4; let mut w: Vec<[u8; 4]> = key.chunks_exact(4).map(|c| c.try_into().unwrap()).collect(); let mut rc = 1u8;
        for i in n..4 * (n + 7) { let mut t = w[i - 1]; if i % n == 0 { t = [s[t[1] as usize] ^ rc, s[t[2] as usize], s[t[3] as usize], s[t[0] as usize]]; rc = x2(rc) } else if n > 6 && i % n == 4 { t = t.map(|b| s[b as usize]) } let a = w[i - n]; w.push([a[0] ^ t[0], a[1] ^ t[1], a[2] ^ t[2], a[3] ^ t[3]]) }
        Aes { w: w.chunks_exact(4).map(|c| c.concat().try_into().unwrap()).collect(), s, inv }
    }
    fn block(&self, b: &[u8; 16]) -> [u8; 16] {
        let mut a = *b; let last = self.w.len() - 1; for i in 0..16 { a[i] ^= self.w[0][i] }
        for r in 1..=last { let mut t = [0; 16]; for i in 0..16 { t[i] = self.s[a[(i + 4 * (i % 4)) % 16] as usize] } if r < last { for c in t.chunks_exact_mut(4) { let x = [c[0], c[1], c[2], c[3]]; for i in 0..4 { c[i] = x2(x[i]) ^ x2(x[(i + 1) % 4]) ^ x[(i + 1) % 4] ^ x[(i + 2) % 4] ^ x[(i + 3) % 4] } } } for i in 0..16 { a[i] = t[i] ^ self.w[r][i] } } a
    }
    fn back(&self, b: &[u8; 16], m: &[[u8; 256]; 4]) -> [u8; 16] {
        let mut a = *b; let last = self.w.len() - 1; for i in 0..16 { a[i] ^= self.w[last][i] }
        for r in (0..last).rev() { let mut t = [0; 16]; for i in 0..16 { t[(i + 4 * (i % 4)) % 16] = self.inv[a[i] as usize] } for i in 0..16 { t[i] ^= self.w[r][i] } if r > 0 { for c in t.chunks_exact_mut(4) { let x = [c[0], c[1], c[2], c[3]]; for i in 0..4 { c[i] = m[0][x[i] as usize] ^ m[1][x[(i + 1) % 4] as usize] ^ m[2][x[(i + 2) % 4] as usize] ^ m[3][x[(i + 3) % 4] as usize] } } } a = t } a
    }
    fn cbc(&self, iv: &[u8; 16], s: &[u8]) -> Vec<u8> { let m = [14, 11, 13, 9].map(|k| { let mut t = [0; 256]; for i in 0..256 { t[i] = times(i as u8, k) } t }); let mut p = *iv; let mut o = Vec::with_capacity(s.len()); for c in s.chunks_exact(16) { let c: [u8; 16] = c.try_into().unwrap(); let d = self.back(&c, &m); o.extend((0..16).map(|i| d[i] ^ p[i])); p = c } o }
    fn cbc_on(&self, iv: &[u8; 16], s: &[u8]) -> Vec<u8> { let mut p = *iv; let mut o = Vec::with_capacity(s.len()); for c in s.chunks_exact(16) { let mut x = [0; 16]; for i in 0..16 { x[i] = c[i] ^ p[i] } p = self.block(&x); o.extend(p) } o }
}

#[cfg(test)]
mod tests {
    use super::*; use crate::hex;
    #[test]
    fn the_published_examples() {
        assert_eq!(hex(&md5(b"")), "d41d8cd98f00b204e9800998ecf8427e"); assert_eq!(hex(&md5(b"12345678901234567890123456789012345678901234567890123456789012345678901234567890")), "57edf4a22be3c955ac49da2e2107b67a");
        assert_eq!(hex(&rc4(b"Key", b"Plaintext")), "bbf316e8d940af0ad3");
        let (p, k): (Vec<u8>, Vec<u8>) = ((0..16).map(|i| i * 17).collect(), (0..32).collect()); let p: [u8; 16] = p.try_into().unwrap(); // FIPS 197, appendix C
        for (n, want) in [(16, "69c4e0d86a7b0430d8cdb78070b4c55a"), (32, "8ea2b7ca516745bfeafc49904b496089")] { let a = Aes::new(&k[..n]); let c = a.block(&p); assert_eq!(hex(&c), want); assert_eq!(a.cbc(&[0; 16], &c), p) }
    }
}
