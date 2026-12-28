//! `pythia launch "a cat that trades at night"`: the model names a coin, Phidias draws it, and Pons launches it
//! once its ticker has been typed by hand.
use crate::*;
use pythia_agent::pons::{self, Coin, Pons};
use std::{io::IsTerminal, time::Duration};

fn line(q: &str) -> String { print!("{q}"); std::io::stdout().flush().ok(); let mut s = String::new(); if std::io::stdin().read_line(&mut s).unwrap_or(0) == 0 { println!(); die("nothing was launched") } s.trim().into() }
/// A line that does not show while it is typed or pasted.
fn hidden(q: &str) -> String {
    use crossterm::{event::{self, Event, KeyCode, KeyEventKind, KeyModifiers}, terminal}; if !std::io::stdin().is_terminal() { return line(q) } print!("{q}"); std::io::stdout().flush().ok(); terminal::enable_raw_mode().ok(); let mut s = String::new();
    loop { match event::read() { Ok(Event::Key(k)) if k.kind != KeyEventKind::Release => match k.code { KeyCode::Enter => break, KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => { s.clear(); break } KeyCode::Char(c) => s.push(c), KeyCode::Backspace => { s.pop(); } _ => {} }, Ok(Event::Paste(t)) => s += &t, Err(_) => break, _ => {} } }
    terminal::disable_raw_mode().ok(); println!(); s.trim().into()
}
fn names(idea: &str, a: &Args) -> Vec<(String, String)> {
    let dir = a.s("model").map(|m| resolve(m)).or_else(|| brain::choices().into_iter().find(|c| c.kind != brain::Kind::Get && c.name != "tiny").map(|c| c.dir)); let Some(dir) = dir else { return pons::picks("", idea) };
    let (dir, ad) = if dir.join("adapter_config.json").exists() { match brain::base_of(&dir) { Ok(b) => (b, Some(dir)), Err(_) => return pons::picks("", idea) } } else { (dir, None) }; if !dir.join("tokenizer_config.json").exists() && !dir.join("chat_template.jinja").exists() { return pons::picks("", idea) }
    eprintln!("asking {}…", dir.file_name().map(|n| n.to_string_lossy().replacen("--", "/", 1)).unwrap_or_default()); let (mut m, tok) = load_to_answer(&dir, a); let tpl = template(&dir); if let Some(d) = ad { load_adapter(&mut m, &d) }
    let ids = tok.encode(&ok(tpl.render(&serde_json::json!(pons::ask(idea)), None, true)), false); let stop = tpl.stop_tokens(&tok, &m.cfg.eos); let mut se = Session::new(&m); let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
    pons::picks(&tok.decode(&generate_in(&mut m, &mut se, &ids, 90, &Sampler { temperature: 0.8, top_k: 50, top_p: 0.95, repeat_penalty: 1.1 }, seed, &stop, &mut |_| true).0, true), idea)
}

pub fn launch(a: &Args) {
    let mut desk = brain::desk(); if a.has("key") { let k = match a.s("key") { Some("1") | None => hidden("Your Pons key, made on ponsfamily.com: "), Some(k) => k.to_string() }; if k.is_empty() { ok(desk.save_pons_key("")); println!("No key is kept any more."); return } ok(Pons::new(&k).limits()); ok(desk.save_pons_key(&k)); println!("It works, and it is kept on this computer."); if a.pos.len() < 2 { return } desk = brain::desk() }
    let key = std::env::var("PONS_KEY").unwrap_or_else(|_| desk.pons_key()); if key.is_empty() { die("this needs your Pons key: make one on https://ponsfamily.com with your wallet, then type  pythia launch --key") }
    let idea = a.pos[1..].join(" "); if idea.trim().is_empty() && !a.has("name") { die("say what the coin is about:  pythia launch \"a cat that trades at night\"") } let p = Pons::new(&key); ok(p.open());
    // the picture first: when Phidias does not know the words, nothing else has been asked yet
    let logo = a.s("logo").map(PathBuf::from).unwrap_or_else(|| { let f = PathBuf::from("pythia-coin.png"); let d = a.s("draw").unwrap_or(if idea.trim().is_empty() { a.s("name").unwrap() } else { &idea }); eprintln!("drawing {d}…"); phidias::cli::run("pythia 3d", ["make", d, "-o", "pythia-coin.png", "--size", "1000x1000", "--samples", "48"].iter().map(|s| s.to_string()).collect()); f });
    let image = pons::b64(&fs::read(&logo).unwrap_or_else(|e| die(&format!("{}: {e}", logo.display()))));
    let (name, symbol) = match a.s("name") { Some(n) => (n.to_string(), a.s("symbol").map_or_else(|| pons::plain(n).1, String::from)), None => {
        let v = names(&idea, a); if v.is_empty() { die("no name came out of this; give one with --name and --symbol") } println!(); for (i, (n, s)) in v.iter().enumerate() { println!("  {}  {n}  ${s}", i + 1) }
        let k = line("\nWhich one? A number, or your own as  Name, TICKER: "); match k.parse::<usize>() { Ok(i) if (1..=v.len()).contains(&i) => (v[i - 1].0.clone(), a.s("symbol").unwrap_or(&v[i - 1].1).to_string()), _ => { let (n, s) = k.split_once(',').unwrap_or_else(|| die("nothing was launched")); (n.trim().into(), s.trim().into()) } }
    } };
    let g = |k: &str| a.s(k).unwrap_or("").to_string(); let c = Coin { name, symbol: symbol.trim_start_matches('$').to_uppercase(), image, twitter: g("x"), telegram: g("telegram"), website: g("website"), pair: g("pair") }; ok(p.check(&c));
    println!("\n  {}  ${}\n  picture: {}\n  paired with {}, no coins for anyone at launch, creator fees to the wallet of your key\n\nPons accepts it. Nothing has been sent yet.", c.name, c.symbol, logo.display(), if c.pair.is_empty() { "ETH" } else { &c.pair }); if a.has("check") { return }
    if !line(&format!("Once launched it is public, and it stays. Type {} to launch it: ", c.symbol)).eq_ignore_ascii_case(&c.symbol) { println!("Nothing was launched."); return }
    let once = pythia_link::hex(&pythia_link::random::<16>()); let id = ok(p.launch(&c, &once))["id"].as_str().unwrap_or("").to_string(); let (mut last, mut miss) = (String::new(), 0);
    loop {
        std::thread::sleep(Duration::from_secs(2)); let s = match p.at(&id) { Ok(s) => { miss = 0; s } Err(e) => { miss += 1; if miss > 20 { die(&format!("{e} The launch is {id}: look for it on {} before trying again", pons::SITE)) } continue } }; let st = s["status"].as_str().unwrap_or("").to_string();
        if st == "confirmed" { println!("\n${} is live: {}", c.symbol, s["page"].as_str().unwrap_or(pons::SITE)); return } if let Some(w) = s["why"].as_str() { die(w) } if st != last { eprintln!("{}", if st == "queued" { "Pons has it…" } else { "sent, waiting for the chain…" }); last = st }
    }
}
