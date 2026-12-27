//! The reader against the real chain. Not part of the usual tests, it needs the network:
//! cargo test --release -p pythia-agent --features net --test live -- --ignored --nocapture
//! It takes tokens of the last days as they come and prints how the reading went, not what it says of them.
#![cfg(feature = "net")]
use pythia_agent::chain::{self, Http, Rules};
use std::time::Instant;

#[test]
#[ignore]
fn real_tokens_add_up() {
    let net = Http::new(""); let head = chain::now(&net).unwrap(); let days = |d: u64| head - d * 86_400 * 7; let all = chain::graduates(&net, days(45), days(1)).unwrap(); println!("{} tokens left the launch curve in the last 45 days, {} were launched yesterday", all.len(), chain::launches(&net, days(1), head).unwrap().len()); assert!(all.len() > 5);
    let (mut read, mut slow) = (0, 0.0f64);
    for k in 0..6 {
        let (token, block) = &all[(k * 37 + head as usize % 31) % all.len()]; let at = block + 25_200; let t = Instant::now(); let r = chain::check_at(&net, token, &Rules::default(), Some(at), &mut |_| {}).unwrap(); let s = t.elapsed().as_secs_f64(); slow = slow.max(s);
        let f = &r.facts; let state = |id: &str| r.checks.iter().find(|c| c.id == id).map_or("missing", |c| c.state()); let sum: f64 = f["map"].as_array().unwrap().iter().map(|h| h["pct"].as_f64().unwrap()).sum();
        println!("token {}: {s:.1} s, {} transfers, {} holders, the 40 largest have {sum:.1}%, unread: {:?}", k + 1, f["transfers"], f["holders"], r.checks.iter().filter(|c| c.state() == "unknown").map(|c| c.id).collect::<Vec<_>>());
        assert_eq!(f["on_pons"], true); assert_eq!(f["graduated"], true); assert!(f["block"] == at && sum <= 100.01); assert!(r.name != "?" && !r.symbol.is_empty()); for id in ["launch", "launches", "contract", "locked"] { assert!(matches!(state(id), "ok" | "flag"), "{id}") }
        if f["holders"].is_null() { continue } read += 1; for id in ["wallet", "top", "linked", "liquidity"] { assert!(matches!(state(id), "ok" | "flag"), "{id} {}", r.text().lines().count()) } let l = f["values"]["liquidity"].as_f64().unwrap(); println!("  its pool is with {}, {l:.1}% of the market cap{}", f["pair"], if f["market_cap_usd"].is_null() { ", no price in dollars" } else { "" }); assert!(l > 0.01 && l < 400.0);
        if k < 2 { let again = chain::check_at(&net, token, &Rules::default(), Some(at), &mut |_| {}).unwrap(); assert_eq!((&again.facts["map"], &again.facts["values"], &again.facts["holders"], &again.facts["sqrt"]), (&f["map"], &f["values"], &f["holders"], &f["sqrt"]), "the same block gives the same report"); let m = chain::since(&net, f).unwrap().unwrap(); assert!(m > 0.0 && m.is_finite()); println!("  read twice at the same block: the same report. Its price since then could be read") }
        if k == 5 { let r = chain::check(&net, token, &Rules::default(), &mut |_| {}).unwrap(); println!("  the same token today: {} transfers, {} holders", r.facts["transfers"], r.facts["holders"]) }
    }
    println!("{read} of 6 read in full, the slowest in {slow:.1} s"); assert!(read >= 5);
}
