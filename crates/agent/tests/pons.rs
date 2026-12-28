//! Launching on Pons: what a message asks for, what a model answers, and the whole way to a coin, against a
//! small server that answers as https://docs.ponsfamily.com/launch-api/reference says Pons does.
#![cfg(feature = "net")]
use pythia_agent::{judge::Desk, pons::*};
use serde_json::{json, Value as J};
use std::{collections::HashMap, io::{BufRead, BufReader, Read, Write}, net::TcpListener, sync::{Arc, Mutex}};

const PNG: &[u8] = b"\x89PNG\r\n\x1a\nxx";

#[test]
fn what_a_message_asks_for() {
    let w = |s: &str| wanted(s); let i = |s: &str| w(s).map(|x| x.0);
    for (s, idea) in [("launch a coin about a cat that trades at night", "a cat that trades at night"), ("Launch a memecoin for my dog.", "my dog"), ("can you make me a token about pizza on the moon?", "pizza on the moon"), ("Create a frog coin", "frog"),
        ("lance un coin sur un canard qui fume", "un canard qui fume"), ("crée-moi un jeton sur le chien de mon voisin !", "le chien de mon voisin"), ("Tu peux lancer un token pour les gens qui dorment ?", "les gens qui dorment"), ("please deploy a coin: sleepy banana", "sleepy banana"), ("I want to launch a coin about rainy mondays", "rainy mondays"), ("launch a coin", "")] { assert_eq!(i(s).as_deref(), Some(idea), "{s}") }
    assert_eq!(w("launch a coin called Sleepy Cat ($SLEEPY) about a cat that sleeps all day"), Some(("a cat that sleeps all day".into(), Some("Sleepy Cat".into()), Some("SLEEPY".into()))));
    assert_eq!(w("make a token named Turbo Snail"), Some(("Turbo Snail".into(), Some("Turbo Snail".into()), None))); assert_eq!(w("launch a coin about frogs $FROG"), Some(("frogs".into(), None, Some("FROG".into()))));
    for s in ["How do I launch a coin?", "What is a token?", "make a token analysis of this", "Explain how to launch a coin on Pons", "launch the rocket", "create a poem about a coin", "make a coin flip simulator", "Why do people launch a coin about cats", "start with the token holders", "create a token contract in solidity", "a coin about cats", "", "İ launch a coin"] { assert_eq!(w(s), None, "{s}") }
}

#[test]
fn what_a_model_answers() {
    let p = |s: &str, i: &str| picks(s, i).into_iter().map(|(n, t)| format!("{n}/{t}")).collect::<Vec<_>>().join(" ");
    assert_eq!(p("Night Cat | NCAT\n2. **Moon Paw** | $PAW\n- Trader's Whiskers (WHISK)\nMoon Paw | OTHER\nName | TICKER\nSure! Here are the names you asked for:", "a cat"), "Night Cat/NCAT Moon Paw/PAW Traders Whiskers/WHISKERS");
    assert_eq!(p("<think>Bad | IDEA</think>\nGood One - GOOD\nCat: CATS\nx | 12\ny | a b c\n | NONE\nThird One | THIRD", ""), "Good One/GOOD Cat/CAT Third One/THIRD"); assert_eq!(p("I am sorry, I cannot do that.", "a sleepy banana"), "Sleepy Banana/BANANA"); assert_eq!(p("", ""), "");
    // what small models really answered: letters made up, a list that goes on with the examples
    assert_eq!(p("Night Trader | NIGHTTR\nPenguin Vault | PVT\nCigar Noir | CIGAR\nRobonauts | ROBOTS\nBank Boss | BANK boss", "x"), "Night Trader/TRADER Penguin Vault/PVT Cigar Noir/CIGAR Robonauts/ROBONAUT Bank Boss/BANKBOSS");
    assert_eq!(p("Monday Grandma | MGRAN\nWet Grandma | WETG\nUmbrella Grandma | UMBRA", "my grandmother's lasagna"), "Grandmother Lasagna/LASAGNA"); assert!(p("Rainy Monday | RAINY", "a monday").starts_with("Rainy Monday/RAINY"));
    // the idea leads: a name that speaks of it is first, and when none does, the one made from its words
    assert_eq!(p("Misty Sunset | MISTY\nLava Island | LAVA\nTempest Storm | STORM", "a grumpy penguin"), "Grumpy Penguin/PENGUIN Misty Sunset/MISTY Lava Island/LAVA Tempest Storm/STORM"); assert_eq!(p("Lava Island | LAVA\nPenguin Pride | PRIDE\nMisty Sunset | MISTY", "a grumpy penguin"), "Penguin Pride/PRIDE Lava Island/LAVA Misty Sunset/MISTY");
    assert_eq!(name("  a   name — that is much, much too long to be the name of a coin "), "a name that is much much too"); assert_eq!(name("Pneumonoultramicroscopicsilicovolcano"), "Pneumonoultramicroscopicsilicovo"); assert_eq!(symbol("$be st-coin-ever!"), "BESTCOINEV");
    for (i, n, s) in [("a cat that trades at night", "Cat Trades Night", "TRADES"), ("un canard qui fume un cigare", "Canard Fume Cigare", "CIGARE"), ("", "", "")] { assert_eq!(plain(i), (n.to_string(), s.to_string())) }
    let a = ask("x"); assert_eq!(a.len(), 6); assert_eq!(picks(a[2]["content"].as_str().unwrap(), "turtle shell turbo").len(), 5); assert_eq!(picks(a[4]["content"].as_str().unwrap(), "monday rain wet grey umbrella puddle").len(), 5);
}

#[test]
fn what_is_sent() {
    let c = Coin { name: "Night Cat".into(), symbol: "$ncat".into(), image: format!("data:image/png;base64,{}", b64(PNG)), twitter: "@nightcat".into(), website: "pythialearning.fun".into(), ..Default::default() };
    assert_eq!(c.body().unwrap(), json!({"name": "Night Cat", "symbol": "NCAT", "image_base64": b64(PNG), "socials": {"twitter": "nightcat", "website": "pythialearning.fun"}}));
    assert_eq!(Coin { pair: "0xabc".into(), twitter: "".into(), website: "".into(), ..c.clone() }.body().unwrap(), json!({"name": "Night Cat", "symbol": "NCAT", "image_base64": b64(PNG), "pair_token": "0xabc"}));
    for (x, why) in [(Coin { name: "".into(), ..c.clone() }, "name"), (Coin { name: "Cat & Dog".into(), ..c.clone() }, "letters"), (Coin { name: "a".repeat(33), ..c.clone() }, "32"), (Coin { symbol: "TOOLONGTICKER".into(), ..c.clone() }, "10"), (Coin { symbol: "A B".into(), ..c.clone() }, "ticker"), (Coin { image: "".into(), ..c.clone() }, "picture"), (Coin { image: "aGVsbG8=".into(), ..c.clone() }, "PNG"), (Coin { image: "/9j/".to_string() + &"A".repeat(7_000_000), ..c.clone() }, "5 MB")] { let e = x.body().unwrap_err(); assert!(e.contains(why), "{e}") }
    for (b, s) in [(&b""[..], ""), (b"f", "Zg=="), (b"fo", "Zm8="), (b"foo", "Zm9v"), (b"foobar", "Zm9vYmFy"), (&[255, 254, 253, 0], "//79AA==")] { assert_eq!(b64(b), s) }
}

/// Pons, as its pages describe it.
fn pretend() -> (String, Arc<Mutex<Vec<String>>>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap(); let at = format!("http://{}", l.local_addr().unwrap()); let log: Arc<Mutex<Vec<String>>> = Arc::default(); let out = log.clone();
    std::thread::spawn(move || { let mut made: HashMap<String, (J, usize)> = HashMap::new(); let mut drops = 1; for s in l.incoming().flatten() {
        let mut r = BufReader::new(s); let mut first = String::new(); if r.read_line(&mut first).unwrap_or(0) == 0 { continue } let mut h: HashMap<String, String> = HashMap::new(); loop { let mut x = String::new(); r.read_line(&mut x).unwrap(); if x.trim().is_empty() { break } let (k, v) = x.trim().split_once(':').unwrap(); h.insert(k.to_lowercase(), v.trim().into()); }
        let mut b = vec![0; h.get("content-length").map_or(0, |x| x.parse().unwrap())]; r.read_exact(&mut b).unwrap(); let b: J = serde_json::from_slice(&b).unwrap_or(J::Null); let f: Vec<&str> = first.split_whitespace().collect(); let (m, p) = (f[0], f[1]); log.lock().unwrap().push(format!("{m} {p}")); assert!(h["user-agent"].starts_with("Pythia/"));
        let no = |c: u16, k: &str| (c, json!({"error": {"code": k, "message": "a message", "retry_after": 5}})); let good = h.get("authorization").is_some_and(|a| a == "Bearer pons_live_good");
        let (code, j) = if p == "/status" { (200, json!({"accepting_launches": true})) } else if p == "/quote-assets" { (200, json!({"quote_assets": [{"pair_token": "ETH", "symbol": "ETH"}]})) } else if !good { no(401, "unauthorized") } else if p == "/account/limits" { (200, json!({"wallet_launches_today": 1})) }
            else if p == "/launches/preview" { if b["name"] == "Bad Word" { no(422, "name_blocked") } else { (200, json!({"ok": true, "predicted_token": "0x1"})) } }
            else if m == "POST" { let k = h["idempotency-key"].clone(); if b["symbol"] == "DOWN" && drops > 0 { drops -= 1; made.insert(k, (b, 0)); continue } // the answer is lost on the way, not the launch
                if made.get(&k).is_some_and(|x| x.0 != b) { no(409, "idempotency_conflict") } else { made.entry(k.clone()).or_insert((b, 0)); (202, json!({"id": format!("lch_{k}"), "status": "queued", "poll_after_ms": 10})) } }
            else { match made.get_mut(p.trim_start_matches("/launches/lch_")) { None => no(404, "not_found"), Some(x) => { x.1 += 1; let s = x.0["symbol"].as_str().unwrap(); (200, match (x.1, s) { (1, _) => json!({"status": "queued"}), (2, _) => json!({"status": "submitted", "tx_hash": "0x2"}), (_, "FAIL") => json!({"status": "failed", "error": {"code": "gas_too_high"}}), _ => json!({"status": "confirmed", "token": "0xT", "tx_hash": "0x2"}) }) } } };
        let t = j.to_string(); write!(r.get_mut(), "HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{t}", t.len()).ok();
    } }); (at, out)
}

#[test]
fn all_the_way_to_a_coin() {
    let (at, log) = pretend(); std::env::set_var("PYTHIA_PONS", &at); let c = Coin { name: "Night Cat".into(), symbol: "NCAT".into(), image: b64(PNG), ..Default::default() }; let p = Pons::new("pons_live_good\n");
    p.open().unwrap(); assert_eq!(p.pairs().unwrap()[0]["symbol"], "ETH"); assert_eq!(p.limits().unwrap()["wallet_launches_today"], 1); assert!(Pons::new("pons_live_bad").limits().unwrap_err().contains("does not know this key")); assert!(Pons::new("").check(&c).unwrap_err().contains("key"));
    p.check(&c).unwrap(); assert!(p.check(&Coin { name: "Bad Word".into(), ..c.clone() }).unwrap_err().contains("Choose another")); assert!(!log.lock().unwrap().iter().any(|x| x == "POST /launches"));
    let id = p.launch(&c, "a1").unwrap()["id"].as_str().unwrap().to_string(); assert_eq!(p.at(&id).unwrap()["status"], "queued"); assert_eq!(p.at(&id).unwrap()["status"], "submitted"); let d = p.at(&id).unwrap(); assert_eq!((d["status"].as_str(), d["page"].as_str()), (Some("confirmed"), Some("https://ponsfamily.com/launchpad/0xT")));
    assert_eq!(p.launch(&c, "a1").unwrap()["id"], id.as_str()); assert!(p.launch(&Coin { symbol: "X2".into(), ..c.clone() }, "a1").is_err());
    // the line goes down in the middle of a launch: asked again under the same key, there is still one coin
    let n = log.lock().unwrap().iter().filter(|x| *x == "POST /launches").count(); assert_eq!(p.launch(&Coin { symbol: "DOWN".into(), ..c.clone() }, "b2").unwrap()["id"], "lch_b2"); assert_eq!(log.lock().unwrap().iter().filter(|x| *x == "POST /launches").count(), n + 2);
    let id = p.launch(&Coin { symbol: "FAIL".into(), ..c }, "c3").unwrap()["id"].as_str().unwrap().to_string(); p.at(&id).unwrap(); p.at(&id).unwrap(); assert!(p.at(&id).unwrap()["why"].as_str().unwrap().contains("No coin was made")); assert!(p.at("../x").is_err()); assert!(p.at("lch_none").is_err());
}

#[test]
fn the_key_stays_in_its_folder() {
    let d = std::env::temp_dir().join(format!("pythia-pons-{}", std::process::id())); let k = Desk::open(&d); assert_eq!(k.pons_key(), ""); assert!(k.save_pons_key("sk-123456789").is_err()); k.save_pons_key(" pons_live_abcdef ").unwrap(); assert_eq!(k.pons_key(), "pons_live_abcdef"); assert_eq!(k.key(), "");
    #[cfg(unix)] { use std::os::unix::fs::PermissionsExt; assert_eq!(std::fs::metadata(d.join("pons.key")).unwrap().permissions().mode() & 0o77, 0) } k.save_pons_key("").unwrap(); assert_eq!(k.pons_key(), ""); std::fs::remove_dir_all(d).ok();
}
