//! A model larger than the memory: the experts at hand. The system would keep the pages read last, and reading a prompt goes round
//! all the experts, layer after layer: by the time it comes back to one, that one has just been thrown out. Here the ones used most
//! often stay, a miss is one large read past the system's cache, and several are on their way at once.
use crate::{safetensors::StFile, Res};
use std::{collections::VecDeque, fs::File, path::Path, sync::{atomic::{AtomicU32, Ordering::*}, Arc, Condvar, Mutex}};

const PAGE: usize = 4096;
/// How many reads go on together: what a solid-state disk needs to give its full speed.
const HANDS: usize = 6;
const NONE: u32 = u32::MAX;

/// A part of an expert in a file.
#[derive(Clone, Copy)]
pub struct Part { pub file: usize, pub from: usize, pub len: usize }
struct Order { file: usize, from: usize, len: usize, to: usize, slot: usize }
struct Line { todo: Mutex<(VecDeque<Order>, bool)>, go: Condvar, left: Vec<AtomicU32>, bad: AtomicU32, done: Mutex<()>, tell: Condvar }

pub struct Shelf { parts: Vec<[Part; 3]>, of: Vec<u32>, who: Vec<u32>, held: Vec<bool>, often: Vec<f32>, per: usize, layers: usize, slot: usize, at: [usize; 3], mem: memmap2::MmapMut, line: Arc<Line>, hands: Vec<std::thread::JoinHandle<()>>, pub reads: u64, pub hits: u64 }

fn direct(p: &Path) -> std::io::Result<File> {
    let mut o = std::fs::OpenOptions::new(); o.read(true); let plain = o.clone();
    #[cfg(target_os = "linux")] { use std::os::unix::fs::OpenOptionsExt; o.custom_flags(if cfg!(target_arch = "aarch64") { 0o200000 } else { 0o40000 }); } // O_DIRECT
    #[cfg(windows)] { use std::os::windows::fs::OpenOptionsExt; o.custom_flags(0x2000_0000); } // FILE_FLAG_NO_BUFFERING
    o.open(p).or_else(|_| plain.open(p))
}
fn read_at(f: &File, b: &mut [u8], at: u64) -> std::io::Result<usize> { #[cfg(unix)] { std::os::unix::fs::FileExt::read_at(f, b, at) } #[cfg(windows)] { std::os::windows::fs::FileExt::seek_read(f, b, at) } #[cfg(not(any(unix, windows)))] { let _ = (f, b, at); Err(std::io::ErrorKind::Unsupported.into()) } }

/// Memory that can still be used without pushing anything else out, in bytes. `PYTHIA_MEMORY` (in GB) says it instead.
pub fn free() -> Option<usize> {
    if let Some(g) = std::env::var("PYTHIA_MEMORY").ok().and_then(|v| v.parse::<f64>().ok()) { return Some((g * 1e9) as usize) }
    #[cfg(target_os = "linux")] {
        let read = |p: &str| std::fs::read_to_string(p).ok(); let num = |p: &str| read(p).and_then(|s| s.trim().parse::<usize>().ok()); let m = read("/proc/meminfo")?; let a = m.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.trim().trim_end_matches(" kB").parse::<usize>().ok()? * 1024;
        // inside a container the limit may be lower than the machine
        let lim = [("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"), ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")].iter().filter_map(|(l, u)| Some(num(l)?.saturating_sub(num(u).unwrap_or(0)))).min().unwrap_or(usize::MAX); return Some(a.min(lim));
    }
    #[cfg(windows)] {
        #[repr(C)] struct M { len: u32, load: u32, v: [u64; 7] } extern "system" { fn GlobalMemoryStatusEx(m: *mut M) -> i32; }
        let mut m = M { len: std::mem::size_of::<M>() as u32, load: 0, v: [0; 7] }; if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 { return Some(m.v[1] as usize) } return None;
    }
    #[cfg(target_os = "macos")] { extern "C" { fn sysctlbyname(n: *const u8, o: *mut u64, l: *mut usize, a: *const u8, b: usize) -> i32; } let (mut v, mut l) = (0u64, 8usize); if unsafe { sysctlbyname(b"hw.memsize\0".as_ptr(), &mut v, &mut l, std::ptr::null(), 0) } == 0 { return Some(v as usize / 10 * 7) } return None; }
    #[allow(unreachable_code)] None
}

impl Shelf {
    /// `parts`: where the three matrices of each expert are, layer after layer, `per` experts in each. `room`: bytes to keep them in.
    pub fn new(files: &[StFile], parts: Vec<[Part; 3]>, per: usize, room: usize) -> Res<Shelf> {
        let mut at = [0; 3]; let mut slot = 0; for i in 0..3 { at[i] = slot; slot += parts.iter().map(|p| (p[i].len + 2 * PAGE).next_multiple_of(PAGE)).max().unwrap_or(0) }
        let n = (room / slot).min(parts.len()); if n < 2 * per.min(16) { return Err(format!("this model needs more memory: {:.1} GB free are not enough to hold a few of its experts", room as f64 / 1e9)) }
        let mem = memmap2::MmapMut::map_anon(n * slot).map_err(|e| format!("{:.1} GB of memory: {e}", (n * slot) as f64 / 1e9))?; #[cfg(target_os = "linux")] { mem.advise(memmap2::Advice::HugePage).ok(); }
        let line = Arc::new(Line { todo: Mutex::new((VecDeque::new(), false)), go: Condvar::new(), left: (0..n).map(|_| AtomicU32::new(0)).collect(), bad: AtomicU32::new(0), done: Mutex::new(()), tell: Condvar::new() });
        let paths = files.iter().map(|f| f.path.clone().ok_or("the model is not in a file".to_string())).collect::<Res<Vec<_>>>()?; let mut hands = vec![];
        for _ in 0..HANDS { let fs = paths.iter().map(|p| direct(p).map_err(|e| format!("{}: {e}", p.display()))).collect::<Res<Vec<File>>>()?; let l = line.clone(); hands.push(std::thread::spawn(move || hand(&fs, &l))) }
        Ok(Shelf { of: vec![NONE; parts.len()], who: vec![NONE; n], held: vec![false; n], often: vec![0.0; parts.len()], per, layers: parts.len() / per, slot, at, mem, line, hands, parts, reads: 0, hits: 0 })
    }
    pub fn room(&self) -> (usize, usize) { (self.who.len(), self.parts.len()) }
    /// `n` tokens went through layer `l`, `many[e]` of them through its expert `e`: how often each one is used, over the last few hundred tokens.
    pub fn count(&mut self, l: usize, n: usize, many: impl Fn(usize) -> usize) { let keep = (1.0 - 1.0 / 128f32).powi(n.min(1 << 20) as i32); for e in 0..self.per { let o = &mut self.often[l * self.per + e]; *o = *o * keep + (1.0 - keep) * many(e) as f32 / n as f32 } }
    /// Is this expert here, whole? It then stays until `leave`.
    pub fn have(&mut self, id: usize) -> bool { let s = self.of[id]; if s == NONE || self.line.left[s as usize].load(Acquire) != 0 { return false } self.held[s as usize] = true; true }
    /// Send for an expert. False when every place is taken by one that is being used.
    pub fn fetch(&mut self, id: usize) -> bool {
        if self.of[id] != NONE { self.held[self.of[id] as usize] = true; return true } let l = id / self.per;
        // the place of the one that will be missed least: seldom used, or else the one whose layer comes back last
        let cost = |w: u32| if w == NONE { -1.0 } else { let w = w as usize; self.often[w] + 0.02 * (1.0 - ((l + self.layers - w / self.per) % self.layers) as f32 / self.layers as f32) * -1.0 };
        let Some(s) = (0..self.who.len()).filter(|&s| !self.held[s] && self.line.left[s].load(Relaxed) == 0).min_by(|a, b| cost(self.who[*a]).total_cmp(&cost(self.who[*b]))) else { return false };
        if self.who[s] != NONE { self.of[self.who[s] as usize] = NONE } self.who[s] = id as u32; self.of[id] = s as u32; self.held[s] = true; self.line.left[s].store(3, Release); self.reads += 1;
        let base = self.mem.as_ptr() as usize + s * self.slot; let mut q = self.line.todo.lock().unwrap();
        for (p, at) in self.parts[id].iter().zip(self.at) { let from = p.from / PAGE * PAGE; q.0.push_back(Order { file: p.file, from, len: p.from + p.len - from, to: base + at, slot: s }) } drop(q); self.line.go.notify_all(); true
    }
    /// Wait until one of these is here; gives back all that are.
    pub fn wait(&mut self, ids: &[usize]) -> Res<Vec<usize>> {
        let l = self.line.clone(); let mut g = l.done.lock().unwrap(); loop {
            if l.bad.load(Acquire) != 0 { return Err("the model file could not be read".into()) } let v: Vec<usize> = ids.iter().copied().filter(|i| self.of[*i] != NONE && l.left[self.of[*i] as usize].load(Acquire) == 0).collect(); if !v.is_empty() { return Ok(v) } g = l.tell.wait(g).unwrap();
        }
    }
    pub fn leave(&mut self, id: usize) { if self.of[id] != NONE { self.held[self.of[id] as usize] = false } }
    /// The bytes of matrix `m` of an expert that is here.
    pub fn bytes(&self, id: usize, m: usize) -> &[u8] { let p = &self.parts[id][m]; let a = self.of[id] as usize * self.slot + self.at[m] + p.from % PAGE; &self.mem[a..a + p.len] }
}
impl Drop for Shelf { fn drop(&mut self) { self.line.todo.lock().unwrap().1 = true; self.line.go.notify_all(); for h in self.hands.drain(..) { h.join().ok(); } } }
fn hand(files: &[File], l: &Line) {
    loop {
        let o = { let mut q = l.todo.lock().unwrap(); loop { if q.1 { return } if let Some(o) = q.0.pop_front() { break o } q = l.go.wait(q).unwrap() } };
        // SAFETY: the place belongs to this read until `left` says it is done; it has room for whole pages at both ends
        let b = unsafe { std::slice::from_raw_parts_mut(o.to as *mut u8, o.len.next_multiple_of(PAGE)) }; let mut n = 0;
        while n < o.len { match read_at(&files[o.file], &mut b[n..], (o.from + n) as u64) { Ok(k) if k > 0 => n += k, Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {} _ => { l.bad.store(1, Release); break } } }
        if l.left[o.slot].fetch_sub(1, AcqRel) == 1 || n < o.len { let _g = l.done.lock().unwrap(); l.tell.notify_all() }
    }
}
