// what a scan becomes: seen READER FILE [FIRST LAST]
fn main() {
    let a: Vec<String> = std::env::args().collect(); let e = pythia_read::scan::Eyes { reader: pythia_scan::Reader::open(std::path::Path::new(&a[1])).unwrap(), step: Box::new(|i, n| { eprintln!("{i} of {n}"); true }) };
    let t = std::time::Instant::now(); let d = pythia_read::open_with(std::path::Path::new(&a[2]), Some(&e)).unwrap(); eprintln!("{} {} in {:.1?}", d.size(), d.note, t.elapsed());
    for (i, p) in d.pages.iter().enumerate() { println!("===== {} {}", i + 1, if p.scan { "scan" } else { "" }); for b in &p.blocks { println!("{}{}", if b.head > 0 { format!("[h{}] ", b.head) } else if b.table { "[table]\n".into() } else { String::new() }, b.text) } }
}
