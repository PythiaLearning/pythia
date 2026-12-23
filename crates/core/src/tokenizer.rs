//! Byte-level BPE tokenizer read from a Hugging Face `tokenizer.json`
//! (GPT-2, Llama 3, Qwen2, SmolLM style pre-tokenizers).
use crate::Res;
use fancy_regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use unicode_normalization::UnicodeNormalization;

const GPT2_PAT: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

enum Pre { Split(Regex), Digits(bool), ByteLevel { prefix: bool, regex: bool } }

pub struct Tokenizer {
    pub vocab: HashMap<String, u32>,
    pub inv: Vec<String>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    pub merge_list: Vec<(String, String)>,
    pub added: Vec<(String, u32, bool)>,
    pre: Vec<Pre>,
    gpt2: Regex,
    nfc: bool,
    ignore_merges: bool,
    b2u: [char; 256],
    u2b: HashMap<char, u8>,
    pub bos: Option<u32>,
    pub pre_kind: String,
    cache: std::cell::RefCell<HashMap<String, Vec<u32>>>,
}

fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone(); let mut n = 0;
    for b in 0..256u32 { if !bs.contains(&b) { bs.push(b); cs.push(256 + n); n += 1; } }
    let mut t = [' '; 256];
    for (b, c) in bs.iter().zip(cs) { t[*b as usize] = char::from_u32(c).unwrap() }
    t
}

fn split_isolated(re: &Regex, s: &str, out: &mut Vec<String>) {
    let mut last = 0;
    for m in re.find_iter(s) {
        let m = match m { Ok(m) => m, Err(_) => break };
        if m.start() > last { out.push(s[last..m.start()].to_string()) }
        if m.end() > m.start() { out.push(m.as_str().to_string()) }
        last = m.end();
    }
    if last < s.len() { out.push(s[last..].to_string()) }
}

impl Tokenizer {
    pub fn from_json(s: &str) -> Res<Tokenizer> {
        let v: Value = serde_json::from_str(s).map_err(|e| format!("tokenizer.json: {e}"))?;
        let m = &v["model"];
        if m["type"].as_str() != Some("BPE") { return Err(format!("tokenizer model {:?} not supported (BPE only)", m["type"])); }
        if m["byte_fallback"].as_bool().unwrap_or(false) { return Err("byte_fallback BPE (sentencepiece style) not supported yet".into()); }
        let mut vocab = HashMap::new();
        for (k, id) in m["vocab"].as_object().ok_or("tokenizer: no vocab")? { vocab.insert(k.clone(), id.as_u64().unwrap() as u32); }
        let mut added = vec![];
        if let Some(a) = v["added_tokens"].as_array() {
            for t in a { let c = t["content"].as_str().unwrap_or("").to_string(); let id = t["id"].as_u64().unwrap() as u32; added.push((c.clone(), id, t["special"].as_bool().unwrap_or(false))); vocab.entry(c).or_insert(id); }
        }
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let mx = vocab.values().cloned().max().unwrap_or(0) as usize;
        let mut inv = vec![String::new(); mx + 1];
        for (k, &id) in &vocab { inv[id as usize] = k.clone() }
        let mut merges = HashMap::new(); let mut merge_list = vec![];
        for (rank, mg) in m["merges"].as_array().ok_or("tokenizer: no merges")?.iter().enumerate() {
            let (a, b) = match mg {
                Value::String(s) => { let mut it = s.splitn(2, ' '); (it.next().unwrap_or("").to_string(), it.next().unwrap_or("").to_string()) }
                Value::Array(p) => (p[0].as_str().unwrap_or("").to_string(), p[1].as_str().unwrap_or("").to_string()),
                _ => continue,
            };
            if let (Some(&ia), Some(&ib), Some(&ic)) = (vocab.get(&a), vocab.get(&b), vocab.get(&format!("{a}{b}"))) { merges.insert((ia, ib), (rank as u32, ic)); }
            merge_list.push((a, b));
        }
        let mut pre = vec![]; let mut pre_kind = "gpt-2".to_string();
        fn walk(p: &Value, pre: &mut Vec<Pre>, kind: &mut String) -> Res<()> {
            match p["type"].as_str() {
                None => {}
                Some("Sequence") => for x in p["pretokenizers"].as_array().ok_or("bad Sequence")? { walk(x, pre, kind)? },
                Some("Split") => {
                    if p["behavior"].as_str() != Some("Isolated") || p["invert"].as_bool().unwrap_or(false) { return Err("Split pre-tokenizer: only Isolated is supported".into()); }
                    let pat = p["pattern"]["Regex"].as_str().map(|s| s.to_string())
                        .or(p["pattern"]["String"].as_str().map(|s| fancy_regex::escape(s).to_string())).ok_or("Split: no pattern")?;
                    // name of the matching pre-tokenizer in llama.cpp (used by the GGUF export)
                    *kind = if pat.contains(r"\p{N}{1,3}") { "llama-bpe".into() } else if pat.contains(r"\p{N}|") { "qwen2".into() } else { "gpt-2".into() };
                    pre.push(Pre::Split(Regex::new(&pat).map_err(|e| format!("pre-tokenizer regex: {e}"))?));
                }
                Some("Digits") => { *kind = "smollm".into(); pre.push(Pre::Digits(p["individual_digits"].as_bool().unwrap_or(false))) }
                Some("ByteLevel") => pre.push(Pre::ByteLevel { prefix: p["add_prefix_space"].as_bool().unwrap_or(false), regex: p["use_regex"].as_bool().unwrap_or(true) }),
                Some(t) => return Err(format!("pre-tokenizer {t} not supported")),
            }
            Ok(())
        }
        walk(&v["pre_tokenizer"], &mut pre, &mut pre_kind)?;
        if !pre.iter().any(|p| matches!(p, Pre::ByteLevel { .. })) { return Err("tokenizer is not byte-level".into()); }
        let nfc = match v["normalizer"]["type"].as_str() {
            None => false, Some("NFC") => true,
            Some("Sequence") => { let ns = v["normalizer"]["normalizers"].as_array().cloned().unwrap_or_default(); if ns.iter().all(|n| n["type"].as_str() == Some("NFC")) { !ns.is_empty() } else { return Err("normalizer not supported".into()) } }
            Some(t) => return Err(format!("normalizer {t} not supported")),
        };
        // BOS added by the post-processor (e.g. Llama 3)
        let mut bos = None;
        let pp = &v["post_processor"];
        let tp = if pp["type"].as_str() == Some("Sequence") { pp["processors"].as_array().and_then(|a| a.iter().find(|x| x["type"].as_str() == Some("TemplateProcessing")).cloned()) } else if pp["type"].as_str() == Some("TemplateProcessing") { Some(pp.clone()) } else { None };
        if let Some(tp) = tp { if let Some(first) = tp["single"].as_array().and_then(|a| a.first()) { if let Some(id) = first["SpecialToken"]["id"].as_str() { bos = vocab.get(id).cloned() } } }
        let b2u = bytes_to_unicode(); let u2b = b2u.iter().enumerate().map(|(i, c)| (*c, i as u8)).collect();
        Ok(Tokenizer { vocab, inv, merges, merge_list, added, pre, gpt2: Regex::new(GPT2_PAT).unwrap(), nfc, ignore_merges: m["ignore_merges"].as_bool().unwrap_or(false), b2u, u2b, bos, pre_kind, cache: Default::default() })
    }

    pub fn vocab_size(&self) -> usize { self.inv.len() }

    fn bpe(&self, w: &str, out: &mut Vec<u32>) {
        if let Some(c) = self.cache.borrow().get(w) { out.extend_from_slice(c); return; }
        let res: Vec<u32> = if self.ignore_merges && self.vocab.contains_key(w) { vec![self.vocab[w]] } else {
            let mut ids: Vec<u32> = w.chars().filter_map(|c| self.vocab.get(c.to_string().as_str()).cloned()).collect();
            loop {
                let mut best: Option<(u32, usize, u32)> = None;
                for i in 0..ids.len().saturating_sub(1) {
                    if let Some(&(r, nid)) = self.merges.get(&(ids[i], ids[i + 1])) { if best.map_or(true, |b| r < b.0) { best = Some((r, i, nid)) } }
                }
                match best { Some((_, i, nid)) => { ids[i] = nid; ids.remove(i + 1); } None => break }
            }
            ids
        };
        if self.cache.borrow().len() < 200_000 { self.cache.borrow_mut().insert(w.to_string(), res.clone()); }
        out.extend(res);
    }

    fn encode_plain(&self, s: &str, first: bool, out: &mut Vec<u32>) {
        let s: String = if self.nfc { s.nfc().collect() } else { s.to_string() };
        let mut pieces = vec![s];
        for p in &self.pre {
            let mut next = vec![];
            match p {
                Pre::Split(re) => for x in &pieces { split_isolated(re, x, &mut next) },
                Pre::Digits(ind) => for x in &pieces {
                    let mut cur = String::new(); let mut cur_d = false;
                    for c in x.chars() {
                        let d = c.is_ascii_digit() || c.is_numeric() && c.is_ascii();
                        if !cur.is_empty() && (d != cur_d || (d && *ind)) { next.push(std::mem::take(&mut cur)) }
                        cur.push(c); cur_d = d;
                    }
                    if !cur.is_empty() { next.push(cur) }
                },
                Pre::ByteLevel { prefix, regex } => {
                    for (i, x) in pieces.iter().enumerate() {
                        let x = if *prefix && first && i == 0 && !x.starts_with(' ') { format!(" {x}") } else { x.clone() };
                        if *regex { split_isolated(&self.gpt2, &x, &mut next) } else { next.push(x) }
                    }
                }
            }
            pieces = next;
        }
        for p in pieces { let m: String = p.bytes().map(|b| self.b2u[b as usize]).collect(); self.bpe(&m, out) }
    }

    /// Encode text. Added/special tokens written literally in the text are recognised.
    pub fn encode(&self, s: &str, add_bos: bool) -> Vec<u32> {
        let mut out = vec![]; if add_bos { if let Some(b) = self.bos { out.push(b) } }
        let mut last = 0; let bytes = s.as_bytes(); let mut i = 0; let mut first = true;
        while i < s.len() {
            if !s.is_char_boundary(i) { i += 1; continue; }
            let hit = self.added.iter().find(|(c, _, _)| !c.is_empty() && bytes[i..].starts_with(c.as_bytes()));
            if let Some((c, id, _)) = hit {
                if i > last { self.encode_plain(&s[last..i], first, &mut out); }
                out.push(*id); i += c.len(); last = i; first = false;
            } else { i += 1 }
        }
        if last < s.len() { self.encode_plain(&s[last..], first, &mut out) }
        out
    }
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut b: Vec<u8> = vec![];
        for &id in ids {
            if let Some(a) = self.added.iter().find(|a| a.1 == id) { if !(skip_special && a.2) { b.extend_from_slice(a.0.as_bytes()) } continue; }
            if let Some(t) = self.inv.get(id as usize) { for c in t.chars() { if let Some(&x) = self.u2b.get(&c) { b.push(x) } else { b.extend_from_slice(c.to_string().as_bytes()) } } }
        }
        String::from_utf8_lossy(&b).into_owned()
    }
    pub fn token_id(&self, s: &str) -> Option<u32> { self.vocab.get(s).cloned().or_else(|| self.added.iter().find(|a| a.0 == s).map(|a| a.1)) }
    /// Raw bytes of one token (a token can hold part of a UTF-8 character).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        if let Some(a) = self.added.iter().find(|a| a.1 == id) { return a.0.as_bytes().to_vec(); }
        self.inv.get(id as usize).map(|t| t.chars().map(|c| self.u2b.get(&c).cloned().unwrap_or(b'?')).collect()).unwrap_or_default()
    }
    /// Printable form of one token: its text, or its bytes in hex when it is only part of a character.
    pub fn token_label(&self, id: u32) -> String {
        let b = self.token_bytes(id);
        match std::str::from_utf8(&b) { Ok(s) => s.to_string(), Err(_) => b.iter().map(|x| format!("<{x:02X}>")).collect::<Vec<_>>().join("") }
    }
}
