//! The two networks come once from Hugging Face, from those who made them, and stay in the folder of the reader. Each one is
//! named by the very version that was tested here, and by the sum of its bytes: another file is refused.
use std::{fs, io::{Read, Write}, path::Path, sync::atomic::{AtomicBool, Ordering}, time::{Duration, Instant}};
/// The name it has here, where it comes from, its size and its SHA-256.
const FROM: [(&str, &str, u64, &str); 2] = [
    ("lines.onnx", "PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/28fe5895c24fd108c19eb3e8479f4ab385fbfc62/inference.onnx", 9_880_512, "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e"),
    ("words.onnx", "PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/b8f84f0b80c529de40b4fbb3544b84fa7233a513/inference.onnx", 21_159_378, "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634"),
];
pub const SIZE: u64 = FROM[0].2 + FROM[1].2;
const LOST: &str = "The connection was lost. Try again: it goes on from where it stopped.";

/// `tell` hears how much is here, out of `SIZE`. What was received before a stop is kept.
pub fn get(dir: &Path, stop: &AtomicBool, tell: &dyn Fn(u64)) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| e.to_string())?; let base = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into()); let mut before = 0;
    for (name, from, size, sum) in FROM {
        let (dest, tmp) = (dir.join(name), dir.join(format!("{name}.part"))); if dest.is_file() { before += size; tell(before); continue } let mut tries = 0; let mut last = Instant::now();
        loop {
            let mut had = fs::metadata(&tmp).map_or(0, |m| m.len()); if had > size { fs::remove_file(&tmp).ok(); had = 0 } if had == size { break } if stop.load(Ordering::SeqCst) { return Err("Download stopped.".into()) }
            let mut q = ureq::get(&format!("{base}/{from}")); if had > 0 { q = q.set("Range", &format!("bytes={had}-")) }
            match q.call() {
                Ok(r) => { let on = r.status() == 206; let mut done = if on { had } else { 0 }; let mut w = fs::OpenOptions::new().create(true).write(true).append(on).truncate(!on).open(&tmp).map_err(|e| e.to_string())?; let mut rd = r.into_reader(); let mut b = vec![0u8; 1 << 18];
                    while let Ok(n) = rd.read(&mut b) { if n == 0 { break } if stop.load(Ordering::SeqCst) { return Err("Download stopped.".into()) } w.write_all(&b[..n]).map_err(|e| e.to_string())?; done += n as u64; tries = 0; if last.elapsed().as_millis() > 100 { last = Instant::now(); tell(before + done) } } }
                Err(ureq::Error::Status(416, _)) => { fs::remove_file(&tmp).ok(); } Err(ureq::Error::Status(c, _)) if c == 404 || c == 401 || c == 403 => return Err("The reader is not where it should be on Hugging Face. A new version of Pythia will know where it is.".into()), Err(_) => {}
            }
            if fs::metadata(&tmp).map_or(0, |m| m.len()) < size { tries += 1; if tries > 4 { return Err(LOST.into()) } std::thread::sleep(Duration::from_secs(tries)) }
        }
        use sha2::Digest; let mut h = sha2::Sha256::new(); let mut f = fs::File::open(&tmp).map_err(|e| e.to_string())?; std::io::copy(&mut f, &mut h).map_err(|e| e.to_string())?; let is: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        if is != sum { fs::remove_file(&tmp).ok(); return Err("What came is not the reader that was asked for. Nothing was kept.".into()) } drop(f); fs::rename(&tmp, &dest).map_err(|e| e.to_string())?; before += size; tell(before)
    } Ok(())
}
