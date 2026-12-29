use crate::{util::*, Res};
use serde_json::{Map, Value};
use std::collections::HashMap;

/// File bytes: read into memory, or memory-mapped so a large model is never copied whole.
pub enum Bytes { Owned(Vec<u8>), #[cfg(not(target_arch = "wasm32"))] Mapped(memmap2::Mmap) }
impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] { match self { Bytes::Owned(v) => v, #[cfg(not(target_arch = "wasm32"))] Bytes::Mapped(m) => m } }
}

pub struct StFile { pub data: Bytes, pub start: usize, pub tensors: HashMap<String, (String, Vec<usize>, usize, usize)>, pub meta: HashMap<String, String>, /** where it was read from */ pub path: Option<std::path::PathBuf> }

impl StFile {
    /// Map a file from disk; tensors are read from it only when asked for.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &std::path::Path) -> Res<StFile> {
        let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        // SAFETY: the file is only read; Pythia never writes to a model file it has open.
        let m = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(StFile { path: Some(path.to_path_buf()), ..StFile::from_bytes(Bytes::Mapped(m))? })
    }
    pub fn parse(data: Vec<u8>) -> Res<StFile> { StFile::from_bytes(Bytes::Owned(data)) }
    pub fn from_bytes(data: Bytes) -> Res<StFile> {
        if data.starts_with(b"GGUF") { return crate::gguf::open(data) }
        if data.len() < 8 { return Err("safetensors: file too small".into()); }
        let n = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        if 8 + n > data.len() { return Err("safetensors: bad header length".into()); }
        let h: Value = serde_json::from_slice(&data[8..8 + n]).map_err(|e| format!("safetensors header: {e}"))?;
        let mut tensors = HashMap::new(); let mut meta = HashMap::new();
        for (k, v) in h.as_object().ok_or("safetensors: header is not an object")? {
            if k == "__metadata__" {
                if let Some(o) = v.as_object() { for (a, b) in o { meta.insert(a.clone(), b.as_str().unwrap_or("").to_string()); } }
                continue;
            }
            let dt = v["dtype"].as_str().unwrap_or("").to_string();
            let shape: Vec<usize> = v["shape"].as_array().map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect()).unwrap_or_default();
            let off = v["data_offsets"].as_array().ok_or("safetensors: missing offsets")?;
            let (s, e) = (off[0].as_u64().unwrap_or(0) as usize, off[1].as_u64().unwrap_or(0) as usize);
            tensors.insert(k.clone(), (dt, shape, s, e));
        }
        Ok(StFile { data, start: 8 + n, tensors, meta, path: None })
    }
    pub fn shape(&self, name: &str) -> Option<&[usize]> { self.tensors.get(name).map(|t| &t.1[..]) }
    pub fn names(&self) -> Vec<String> { let mut v: Vec<_> = self.tensors.keys().cloned().collect(); v.sort(); v }
    /// Read a tensor as f32: F32, F16, BF16, and the 4, 5 and 8-bit blocks of a GGUF file.
    pub fn get(&self, name: &str) -> Option<Res<(Vec<f32>, Vec<usize>)>> {
        let (dt, shape, s, e) = self.tensors.get(name)?;
        let b = match self.data.get(self.start + s..self.start + e) { Some(b) => b, None => return Some(Err(format!("{name}: out of bounds"))) };
        let v: Vec<f32> = match dt.as_str() {
            "F32" => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "F16" => b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            "BF16" => b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            q => match crate::gguf::unpack(q, b) { Some(v) => v, None => return Some(Err(format!("{name}: dtype {dt} not supported"))) },
        };
        let v = match self.meta.get(&format!("heads:{name}")).and_then(|h| h.parse().ok()) { Some(h) => crate::gguf::unpermute(&v, h, shape[1]), None => v };
        Some(Ok((v, shape.clone())))
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Dt { F32, F16, BF16 }

/// Serialize tensors to the safetensors format.
pub fn write(tensors: &[(String, Vec<usize>, &[f32])], dt: Dt, meta: &[(&str, &str)]) -> Vec<u8> {
    let es = if dt == Dt::F32 { 4 } else { 2 };
    let mut h = Map::new(); let mut off = 0usize;
    if !meta.is_empty() {
        let mut m = Map::new(); for (a, b) in meta { m.insert(a.to_string(), Value::String(b.to_string())); }
        h.insert("__metadata__".into(), Value::Object(m));
    }
    for (name, shape, d) in tensors {
        let n = d.len() * es;
        h.insert(name.clone(), serde_json::json!({"dtype": match dt { Dt::F32 => "F32", Dt::F16 => "F16", Dt::BF16 => "BF16" }, "shape": shape, "data_offsets": [off, off + n]}));
        off += n;
    }
    let mut hs = serde_json::to_string(&Value::Object(h)).unwrap().into_bytes();
    while (8 + hs.len()) % 8 != 0 { hs.push(b' ') }
    let mut out = Vec::with_capacity(8 + hs.len() + off);
    out.extend_from_slice(&(hs.len() as u64).to_le_bytes()); out.extend_from_slice(&hs);
    for (_, _, d) in tensors {
        match dt {
            Dt::F32 => for x in d.iter() { out.extend_from_slice(&x.to_le_bytes()) },
            Dt::F16 => for x in d.iter() { out.extend_from_slice(&f32_to_f16(*x).to_le_bytes()) },
            Dt::BF16 => for x in d.iter() { out.extend_from_slice(&f32_to_bf16(*x).to_le_bytes()) },
        }
    }
    out
}
