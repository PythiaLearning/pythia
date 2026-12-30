// what a scan becomes: seen READER FILE [FIRST LAST]
fn main() {
    let a: Vec<String> = std::env::args().collect(); let dir = std::path::PathBuf::from(&a[1]); if !dir.join("words.onnx").exists() { pythia_read::scan::get(&dir, &std::sync::atomic::AtomicBool::new(false), &|_| {}).unwrap(); }
    let e = pythia_read::scan::Eyes::open(&dir, Box::new(|_, _| true)).unwrap().unwrap(); let t = std::time::Instant::now(); let d = pythia_read::open_with(std::path::Path::new(&a[2]), Some(&e)).unwrap(); eprintln!("{} {} in {:.1?}", d.size(), d.note, t.elapsed());
    for (i, p) in d.pages.iter().enumerate() { println!("===== {} {}", i + 1, if p.scan { "scan" } else { "" }); for b in &p.blocks { println!("{}{}", if b.head > 0 { format!("[h{}] ", b.head) } else if b.table { "[table]\n".into() } else { String::new() }, b.text) } }
}
