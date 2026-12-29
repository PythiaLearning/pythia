fn main() {
    let a: Vec<String> = std::env::args().collect(); match pythia_read::open(std::path::Path::new(&a[1])) {
        Err(e) => eprintln!("{e}"), Ok(d) => { eprintln!("{} {}", d.size(), d.note); for p in &d.pages { if a.len() > 2 && !p.name.is_empty() { println!("[{}]", p.name) } for b in &p.blocks { if a.len() > 2 { print!("{}{} ", b.head, if b.table { "T" } else { "" }) } println!("{}\n", b.text) } println!("\x0c") } }
    }
}
