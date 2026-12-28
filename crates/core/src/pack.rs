//! Several files in one, as an ordinary .zip: an AI somebody gives to somebody else.
use crate::Res;
use std::{fs::File, io::{Read, Write}, path::{Path, PathBuf}};
use zip::{write::SimpleFileOptions, CompressionMethod, ZipArchive, ZipWriter};

/// Writes `made` (name and content) and copies of `files`, each under its own name.
pub fn write(path: &Path, made: &[(String, Vec<u8>)], files: &[PathBuf]) -> Res<()> {
    let err = |e: String| format!("{}: {e}", path.display()); let o = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated).large_file(true);
    let mut z = ZipWriter::new(File::create(path).map_err(|e| err(e.to_string()))?);
    for (n, b) in made { z.start_file(n.as_str(), o).map_err(|e| err(e.to_string()))?; z.write_all(b).map_err(|e| err(e.to_string()))?; }
    for f in files { z.start_file(f.file_name().ok_or("no name")?.to_string_lossy(), o).map_err(|e| err(e.to_string()))?; std::io::copy(&mut File::open(f).map_err(|e| format!("{}: {e}", f.display()))?, &mut z).map_err(|e| err(e.to_string()))?; }
    z.finish().map_err(|e| err(e.to_string()))?; Ok(())
}
/// The files called `names`, and no other, as long as all of it weighs less than `most` once unpacked.
pub fn read(path: &Path, names: &[&str], most: u64) -> Res<Vec<(String, Vec<u8>)>> {
    let mut z = ZipArchive::new(File::open(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?; let (mut out, mut left) = (vec![], most);
    for n in names { let Ok(f) = z.by_name(n) else { continue }; let mut b = vec![]; f.take(left + 1).read_to_end(&mut b).map_err(|e| e.to_string())?; if b.len() as u64 > left { return Err("this file is too large".into()) } left -= b.len() as u64; out.push((n.to_string(), b)) }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn what_goes_in_comes_out() {
        let d = std::env::temp_dir().join(format!("pythia-pack-{}", std::process::id())); std::fs::create_dir_all(&d).unwrap(); let (a, z) = (d.join("a.bin"), d.join("x.pythia")); let big: Vec<u8> = (0..300_000u32).map(|i| (i * 7) as u8).collect(); std::fs::write(&a, &big).unwrap();
        write(&z, &[("head.json".into(), b"{}".to_vec())], &[a]).unwrap(); let r = read(&z, &["head.json", "a.bin", "nope", "../a.bin"], 1 << 20).unwrap(); assert_eq!(r.len(), 2); assert_eq!((&r[0].1[..], &r[1].1), (&b"{}"[..], &big));
        assert!(read(&z, &["a.bin"], 1000).is_err()); std::fs::write(&z, b"not a zip").unwrap(); assert!(read(&z, &["a.bin"], 1000).is_err()); std::fs::remove_dir_all(d).ok();
    }
}
