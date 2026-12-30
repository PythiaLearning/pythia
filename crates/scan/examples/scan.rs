// what is read on a page: scan READER FILE [PAGE]
fn main() {
    let a: Vec<String> = std::env::args().collect(); let r = pythia_scan::Reader::open(std::path::Path::new(&a[1])).unwrap(); let v = std::fs::read(&a[2]).unwrap(); let t = std::time::Instant::now();
    let p = if pythia_scan::page::is_picture(&v) { pythia_scan::page::picture(&v).unwrap() } else { pythia_scan::page::Pages::open(v).unwrap().draw(a[3].parse::<usize>().unwrap() - 1).unwrap().0 }; let d = t.elapsed(); let w = r.read(&p).unwrap(); eprintln!("{} x {}, drawn in {:.2?}, read in {:.2?}", p.w, p.h, d, t.elapsed() - d);
    if std::env::var("SEE").is_ok() { let mut v: Vec<_> = w.iter().filter(|w| w.digit < 0.97).collect(); v.sort_by(|a, b| a.digit.total_cmp(&b.digit)); for w in v { println!("{:.2} {}", w.digit, w.text) } return }
    let mut l = u32::MAX; for w in w { if w.line != l { if l != u32::MAX { println!() } l = w.line; print!("{:.0},{:.0} ", w.x, w.y) } else { print!(" ") } print!("{}", w.text) } println!()
}
