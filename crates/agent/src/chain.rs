//! A token of Robinhood Chain, read from the public node and the public explorer, and checked against the
//! user's rules. Every number comes from the chain and carries the address it was read from; nothing here
//! guesses, and what could not be read is said to be unknown.
//!
//! The launch of a token made on Pons is read in full: who launched it, which wallets the launch exempted
//! from the snipe tax, who bought in the first seconds, where the liquidity went and who holds it.
use crate::{tools, Res};
use serde_json::{json, Value as J};
use std::collections::{BTreeMap, BTreeSet};

pub trait Net { /** the explorer's JSON API, from the path after /api/v2 */ fn api(&self, path: &str) -> Res<J>; /** the node */ fn rpc(&self, method: &str, params: J) -> Res<J>; }

// events, by the hash of their signature
const LAUNCHED: &str = "0x8d4aad4953d0ca700d468f3753aa14432d1b35b43ec6409f051fb6aa43a89607"; // TokenLaunched(token, curve, deployer, pair, config, threshold)
const EXEMPTED: &str = "0xe4b7e48fbd47c2f602bacadee76ad33b16542ddb4997cfc0de04c311adcfa8c7"; // SnipeTaxExempted(account)
const CURVE_BUY: &str = "0xec36bf571f136799e8dc0b0b8bea4b04d8bd3d43de838aab0d5fc21d4cbfc455"; // CurveBuy(buyer, recipient, quoteIn, tokensOut, fee, tax)
const GRADUATED: &str = "0x0a44ef75df69c534f43cd6c1aa3ef8983065fe5fe79ef9e79f6494e6f258c259"; // PoolGraduated(token, positionId, tokens, pair)
const POOL: &str = "0xdd466e674ea557f56295e2d0218a125ea4b4f0f6f3307b95f85e6110838d6438"; // Uniswap V4 Initialize(id, currency0, currency1, …)
const LOCKED: &str = "0x2cabb2a2973327d5863ceb4707e9441851243897e86d587ee35943599752eb54"; // PositionLocked(token, tokenId)
/// Most blocks the node searches in one call.
const SPAN: u64 = 10_000_000;
/// Blocks after the launch that count as its first seconds (about seven blocks a second).
const FIRST: u64 = 35;
/// A wallet that has sent this many transactions is an exchange, a bridge or a relayer: sharing it links nobody.
const SERVICE: f64 = 5000.0;
const ZERO: &str = "0x0000000000000000000000000000000000000000";

/// What the user accepts. Percentages, but for `max_launches`.
#[derive(Clone, Debug, PartialEq)]
pub struct Rules { pub max_wallet: f64, pub max_top: f64, pub max_linked: f64, pub max_launch: f64, pub min_ratio: f64, pub min_locked: f64, pub max_launches: f64 }
impl Default for Rules { fn default() -> Rules { Rules { max_wallet: 5.0, max_top: 30.0, max_linked: 10.0, max_launch: 5.0, min_ratio: 5.0, min_locked: 80.0, max_launches: 5.0 } } }
impl Rules {
    /// Name, meaning and value of each rule, in the order they are shown.
    pub fn list(&self) -> [(&'static str, &'static str, f64); 7] {
        [("wallet", "largest wallet, at most %", self.max_wallet), ("top", "top 10 wallets together, at most %", self.max_top), ("linked", "wallets linked to each other, at most %", self.max_linked), ("launch", "bought by insiders at launch, at most %", self.max_launch),
         ("liquidity", "liquidity against market cap, at least %", self.min_ratio), ("locked", "liquidity locked, at least %", self.min_locked), ("launches", "earlier tokens by the same wallet, at most", self.max_launches)]
    }
    pub fn set(&mut self, name: &str, v: f64) -> Res<()> {
        if !v.is_finite() || v < 0.0 { return Err("a rule is a number, zero or more".into()) }
        *match name { "wallet" => &mut self.max_wallet, "top" => &mut self.max_top, "linked" => &mut self.max_linked, "launch" => &mut self.max_launch, "liquidity" => &mut self.min_ratio, "locked" => &mut self.min_locked, "launches" => &mut self.max_launches, n => return Err(format!("there is no rule called {n}")) } = v; Ok(())
    }
    pub fn to_json(&self) -> J { J::Object(self.list().iter().map(|(n, _, v)| (n.to_string(), json!(v))).collect()) }
    pub fn from_json(j: &J) -> Rules { let mut r = Rules::default(); if let Some(o) = j.as_object() { for (k, v) in o { if let Some(v) = v.as_f64() { r.set(k, v).ok(); } } } r }
}

/// `ok`: within the rules, outside them, or (None) not something that could be read.
#[derive(Clone, Debug)]
pub struct Check { pub id: &'static str, pub ok: Option<bool>, pub title: String, pub text: String, pub who: Vec<String> }
#[derive(Clone, Debug)]
pub struct Report { pub address: String, pub name: String, pub symbol: String, pub facts: J, pub checks: Vec<Check>, /** arguments for the tools of the agent, tool by tool */ pub data: serde_json::Map<String, J> }
impl Check {
    /// "ok", "flag", "note" for what no rule is about, "unknown" for what could not be read.
    pub fn state(&self) -> &'static str { match self.ok { Some(true) => "ok", Some(false) => "flag", None if self.id == "deployer" => "note", None => "unknown" } }
}
pub(crate) fn verdict(f: usize, u: usize) -> String {
    let u = if u > 0 { format!(", {u} could not be checked") } else { String::new() };
    match f { 0 => format!("Within your rules{u}. That is not a promise: it says what the chain shows today."), 1 => format!("1 of your rules is broken{u}."), n => format!("{n} of your rules are broken{u}.") }
}
impl Report {
    pub fn flags(&self) -> usize { self.checks.iter().filter(|c| c.ok == Some(false)).count() }
    /// One line, in words that never promise: a clean token can still go to zero.
    pub fn verdict(&self) -> String {
        verdict(self.flags(), self.checks.iter().filter(|c| c.state() == "unknown").count())
    }
    /// The report as plain lines: what the model reads, and what a lesson is written on.
    pub fn text(&self) -> String {
        let mut s = format!("Token {} ({}) on Robinhood Chain, {}\n", self.name, self.symbol, self.address);
        for c in &self.checks { s.push_str(&format!("[{}] {}: {}\n", c.state(), c.title, c.text)) } s
    }
    pub fn to_json(&self) -> J { json!({"address": self.address, "name": self.name, "symbol": self.symbol, "facts": self.facts, "verdict": self.verdict(), "flags": self.flags(), "text": self.text(), "checks": self.checks.iter().map(|c| json!({"id": c.id, "state": c.state(), "title": c.title, "text": c.text, "who": c.who})).collect::<Vec<_>>()}) }
}

// ---------- small readers ----------
pub fn is_address(a: &str) -> bool { a.len() == 42 && a.starts_with("0x") && a[2..].bytes().all(|c| c.is_ascii_hexdigit()) }
/// The first address in what was pasted: a bare address, or a link to an explorer or a chart.
pub fn find_address(s: &str) -> Option<String> { let b = s.as_bytes(); (0..s.len().saturating_sub(41)).filter(|&i| b[i] == b'0' && b[i + 1] == b'x').find_map(|i| { let a = s.get(i..i + 42)?; (is_address(a) && b.get(i + 42).map_or(true, |c| !c.is_ascii_hexdigit())).then(|| a.to_lowercase()) }) }
pub fn short(a: &str) -> String { if a.len() == 42 { format!("{}…{}", &a[..6], &a[38..]) } else { a.into() } }
fn low(v: &J) -> String { v.as_str().unwrap_or("").to_lowercase() }
fn f(v: &J) -> f64 { v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())).unwrap_or(0.0) }
fn hex(s: &str) -> f64 { s.trim_start_matches("0x").chars().fold(0.0, |a, c| a * 16.0 + c.to_digit(16).unwrap_or(0) as f64) }
fn block(v: &J) -> u64 { u64::from_str_radix(v.as_str().unwrap_or("0x0").trim_start_matches("0x"), 16).unwrap_or(0) }
fn topic(l: &J, i: usize) -> String { low(&l["topics"][i]) }
fn who(t: &str) -> String { if t.len() == 66 { format!("0x{}", &t[26..]) } else { String::new() } }
fn pad(a: &str) -> String { format!("0x{:0>64}", a.trim_start_matches("0x").to_lowercase()) }
fn word(l: &J, i: usize) -> f64 { let d = l["data"].as_str().unwrap_or("0x"); d.get(2 + i * 64..2 + (i + 1) * 64).map_or(0.0, hex) }
fn pct(x: f64) -> String { if x >= 10.0 { format!("{x:.1}%") } else if x >= 0.095 { format!("{x:.2}%") } else if x > 0.0 { "under 0.1%".into() } else { "0%".into() } }
pub fn usd(x: f64) -> String { if x >= 1e6 { format!("${:.2}M", x / 1e6) } else if x >= 1000.0 { format!("${:.1}K", x / 1e3) } else { format!("${x:.0}") } }
fn many(n: usize, s: &str) -> String { format!("{n} {s}{}", if n == 1 { "" } else { "s" }) }
/// "2026-12-25T00:00:00.000000Z" in seconds.
fn when(s: &str) -> Option<i64> {
    let n = |a: usize, b: usize| s.get(a..b)?.parse::<i64>().ok(); let (y, m, d) = (n(0, 4)?, n(5, 7)?, n(8, 10)?); let (y2, m2) = if m <= 2 { (y - 1, m + 9) } else { (y, m - 3) };
    let (era, yoe) = (y2.div_euclid(400), y2.rem_euclid(400)); let doe = yoe * 365 + yoe / 4 - yoe / 100 + (153 * m2 + 2) / 5 + d - 1; Some((era * 146097 + doe - 719468) * 86400 + n(11, 13)? * 3600 + n(14, 16)? * 60 + n(17, 19)?)
}
fn keccak(b: &[u8]) -> [u8; 32] { use sha3::Digest; sha3::Keccak256::digest(b).into() }
fn tohex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }

fn logs(net: &dyn Net, addr: &str, topics: J, from: u64, to: u64) -> Res<Vec<J>> {
    let (mut v, mut a) = (vec![], from);
    while a <= to { let b = (a + SPAN - 1).min(to); let r = net.rpc("eth_getLogs", json!([{"address": addr, "topics": topics, "fromBlock": format!("0x{a:x}"), "toBlock": format!("0x{b:x}")}]))?; v.extend(r.as_array().cloned().unwrap_or_default()); a = b + 1 } Ok(v)
}
fn balance(net: &dyn Net, token: &str, w: &str) -> Res<f64> { Ok(hex(net.rpc("eth_call", json!([{"to": token, "data": format!("0x70a08231{}", &pad(w)[2..])}, "latest"]))?.as_str().unwrap_or("0x"))) }
/// Uniswap V4 keeps every pool in one contract: the price and the depth are read from its storage.
fn pool_state(net: &dyn Net, manager: &str, id: &str) -> Res<(f64, f64)> {
    let raw: Vec<u8> = (2..66).step_by(2).filter_map(|i| u8::from_str_radix(id.get(i..i + 2)?, 16).ok()).collect(); if raw.len() != 32 { return Err("bad pool id".into()) }
    let mut k = raw; k.extend([0u8; 31]); k.push(6); let slot = keccak(&k); let mut s3 = slot; let mut c = 3u16; for i in (0..32).rev() { let t = s3[i] as u16 + c; s3[i] = t as u8; c = t >> 8; if c == 0 { break } }
    let load = |s: &[u8]| net.rpc("eth_call", json!([{"to": manager, "data": format!("0x1e2eaeaf{}", tohex(s))}, "latest"])).map(|r| r.as_str().unwrap_or("0x").to_string());
    let (a, l) = (load(&slot)?, load(&s3)?); Ok((a.get(26..66).map_or(0.0, hex) / 2f64.powi(96), l.get(34..66).map_or(0.0, hex)))
}

/// What a holder is, from what the explorer knows of its contract.
fn kind(h: &J) -> &'static str {
    let a = &h["address"]; let addr = low(&a["hash"]); if addr == ZERO || addr.ends_with("00000000000000000000000000000000dead") { return "burn" }
    if a["is_contract"].as_bool() != Some(true) { return "wallet" } if a["proxy_type"].as_str() == Some("eip7702") { return "wallet" }
    let mut n = low(&a["name"]); for i in a["implementations"].as_array().into_iter().flatten() { n.push(' '); n.push_str(&low(&i["name"])) } let has = |w: &[&str]| w.iter().any(|w| n.contains(w));
    if has(&["poolmanager", "pool", "pair", "bondingcurve"]) { "pool" } else if has(&["lock", "vesting"]) { "locked" } else if has(&["account", "wallet", "safe", "erc1967proxy"]) { "wallet" } else { "contract" }
}

/// Read a token and check it. `on` hears what is being read.
pub fn check(net: &dyn Net, token: &str, rules: &Rules, on: &mut dyn FnMut(&str)) -> Res<Report> {
    let token = find_address(token).ok_or("Paste the token's contract: 0x and 40 characters")?; let mut checks: Vec<Check> = vec![]; let mut add = |id: &'static str, ok: Option<bool>, title: &str, text: String, who: Vec<String>| checks.push(Check { id, ok, title: title.into(), text, who });
    on("the token"); let t = net.api(&format!("/tokens/{token}")).map_err(|e| if e.contains("404") { "There is no token at this address on Robinhood Chain".into() } else { e })?;
    if t["type"].as_str() != Some("ERC-20") { return Err("This address is not a token (ERC-20) on Robinhood Chain".into()) }
    let dec = 10f64.powf(f(&t["decimals"])); let supply = f(&t["total_supply"]) / dec; if supply <= 0.0 { return Err("This token has no supply".into()) } let share = |x: f64| 100.0 * x / supply;
    let (name, symbol) = (t["name"].as_str().unwrap_or("?").to_string(), t["symbol"].as_str().unwrap_or("?").to_string()); let info = net.api(&format!("/addresses/{token}"))?; let burned = f(&t["burned_supply"]) / dec;

    on("who holds it"); let hs = net.api(&format!("/tokens/{token}/holders"))?; let holders: Vec<(String, f64, &'static str, String)> = hs["items"].as_array().into_iter().flatten().map(|h| (low(&h["address"]["hash"]), f(&h["value"]) / dec, kind(h), h["address"]["name"].as_str().unwrap_or("").to_string())).collect();
    let owners: Vec<&(String, f64, &'static str, String)> = holders.iter().filter(|h| matches!(h.2, "wallet" | "contract")).collect();

    // the launch
    on("how it was launched"); let head = block(&net.rpc("eth_blockNumber", json!([]))?); let ctx = info["creation_transaction_hash"].as_str().or(info["creation_tx_hash"].as_str()).unwrap_or("").to_string();
    let rc = if ctx.is_empty() { J::Null } else { net.rpc("eth_getTransactionReceipt", json!([ctx]))? }; let start = block(&rc["blockNumber"]); let rl: Vec<J> = rc["logs"].as_array().cloned().unwrap_or_default();
    let born = if start > 0 { net.rpc("eth_getBlockByNumber", json!([format!("0x{start:x}"), false])).ok().map(|b| block(&b["timestamp"]) as i64) } else { None };
    let launch = rl.iter().find(|l| topic(l, 0) == LAUNCHED && who(&topic(l, 1)) == token); let pons = launch.is_some(); let deployer = launch.map(|l| who(&topic(l, 3))).filter(|d| !d.is_empty()).unwrap_or_else(|| low(&rc["from"]));
    let (factory, curve, goal) = launch.map(|l| (low(&l["address"]), who(&topic(l, 2)), word(l, 2))).unwrap_or_default(); let pair = launch.and_then(|l| l["data"].as_str().and_then(|d| d.get(26..66)).map(|a| format!("0x{}", a.to_lowercase()))).unwrap_or_default();
    let exempt: BTreeSet<String> = rl.iter().filter(|l| topic(l, 0) == EXEMPTED && low(&l["address"]) == curve).map(|l| who(&topic(l, 1))).filter(|w| *w != deployer).collect();
    let mut early: BTreeMap<String, f64> = BTreeMap::new();
    if pons { for l in logs(net, &curve, json!([CURVE_BUY]), start, (start + FIRST).min(head))? { *early.entry(who(&topic(&l, 2))).or_default() += word(&l, 1) / dec } }

    // wallets that belong together: exempted by the launch itself, funded by the same wallet, or funded at the same moment as the deployer
    on("where the money of the holders came from"); let mut look: Vec<String> = vec![deployer.clone()]; for w in exempt.iter().chain(early.keys()).chain(owners.iter().filter(|o| share(o.1) >= 0.5 && o.2 == "wallet").take(15).map(|o| &o.0)) { if !look.contains(w) && !w.is_empty() { look.push(w.clone()) } } look.truncate(28);
    let mut first: BTreeMap<String, (String, i64)> = BTreeMap::new(); let mut unread = 0;
    for w in &look { match net.api(&format!("/addresses/{w}/transactions?sort=block_number&order=asc")) { Ok(r) => if let Some(x) = r["items"].as_array().and_then(|v| v.iter().find(|x| low(&x["to"]["hash"]) == *w && low(&x["from"]["hash"]) != *w && f(&x["value"]) > 0.0)) { if let Some(ts) = x["timestamp"].as_str().and_then(when) { first.insert(w.clone(), (low(&x["from"]["hash"]), ts)); } }, Err(e) => { if unread == 0 && w == &deployer { return Err(e) } unread += 1 } } }
    let mut by: BTreeMap<String, Vec<String>> = BTreeMap::new(); for (w, (s, _)) in &first { by.entry(s.clone()).or_default().push(w.clone()) }
    let mut clusters: Vec<(String, Vec<String>)> = vec![];
    for (s, ws) in by { if ws.len() < 2 || holders.iter().any(|h| h.0 == s && h.2 != "wallet") { continue } let n = net.api(&format!("/addresses/{s}/counters")).map(|c| f(&c["transactions_count"])).unwrap_or(f64::MAX); if n < SERVICE { clusters.push((s, ws)) } }
    let same: Vec<String> = first.get(&deployer).map(|(_, t0)| first.iter().filter(|(w, (_, t))| **w != deployer && (t - t0).abs() <= 3).map(|x| x.0.clone()).collect()).unwrap_or_default();
    let held = |w: &str| holders.iter().find(|h| h.0 == w).map(|h| h.1);
    let mut team: BTreeSet<String> = exempt.iter().cloned().chain(same.iter().cloned()).collect(); for (s, ws) in &clusters { if *s == deployer || ws.contains(&deployer) || team.contains(s) || ws.iter().any(|w| team.contains(w)) { team.extend(ws.iter().cloned()); if *s != deployer { team.insert(s.clone()); } } } team.remove(&deployer); team.retain(|w| !w.is_empty());
    let mut now_team = 0.0; let mut now_dep = 0.0; let mut left: BTreeMap<String, f64> = BTreeMap::new();
    for w in team.iter().chain(std::iter::once(&deployer)) { if w.is_empty() { continue } let b = match held(w) { Some(b) => b, None => balance(net, &token, w)? / dec }; left.insert(w.clone(), b); if *w == deployer { now_dep = b } else { now_team += b } }

    // the liquidity
    on("the liquidity"); let (mut liq, mut mcap, mut price, mut locked, mut pool, mut progress) = (None, None, None, None, String::new(), None); let mut grad = None;
    let quote = |p: &str| -> Res<(f64, f64)> { if p == ZERO { Ok((f(&net.api("/stats")?["coin_price"]), 1e18)) } else { let q = net.api(&format!("/tokens/{p}"))?; Ok((f(&q["exchange_rate"]), 10f64.powf(f(&q["decimals"])))) } };
    if pons {
        grad = logs(net, &factory, json!([GRADUATED, pad(&token)]), start, head)?.into_iter().next();
        if let Some(g) = &grad {
            let r = net.rpc("eth_getTransactionReceipt", json!([g["transactionHash"]]))?; let ls: Vec<J> = r["logs"].as_array().cloned().unwrap_or_default();
            locked = Some(if ls.iter().any(|l| topic(l, 0) == LOCKED && who(&topic(l, 1)) == token) { 100.0 } else { 0.0 });
            if let Some(p) = ls.iter().find(|l| topic(l, 0) == POOL && (who(&topic(l, 2)) == token || who(&topic(l, 3)) == token)) {
                pool = topic(p, 1); let (s, l) = pool_state(net, &low(&p["address"]), &pool)?; let first_is_token = who(&topic(p, 2)) == token; let (rate, qd) = quote(&pair)?;
                // the position covers every price, so the reserves follow from the depth and the price
                if s > 0.0 && l > 0.0 { let (r0, r1) = (l / s, l * s); let (q, tk) = if first_is_token { (r1, r0) } else { (r0, r1) }; let p1 = (q / qd) / (tk / dec); if rate > 0.0 { liq = Some(2.0 * q / qd * rate); price = Some(p1 * rate); mcap = Some(p1 * rate * (supply - burned)) } }
            }
        } else if pair == ZERO && goal > 0.0 { let b = hex(net.rpc("eth_getBalance", json!([curve, "latest"]))?.as_str().unwrap_or("0x")); progress = Some((100.0 * b / goal).min(100.0)) }
    }
    if mcap.is_none() { let r = f(&t["exchange_rate"]); if r > 0.0 { price = Some(r); mcap = Some(r * (supply - burned)) } }

    // what the same wallet launched before
    on("what the deployer launched before"); let mut past: Vec<(String, u64)> = vec![]; let mut grown = 0;
    if pons { for l in logs(net, &factory, json!([LAUNCHED, J::Null, J::Null, pad(&deployer)]), 0, head)? { let a = who(&topic(&l, 1)); if a != token { past.push((a, block(&l["blockNumber"]))) } }
        let list = json!(past.iter().rev().take(200).map(|p| pad(&p.0)).collect::<Vec<_>>()); if !past.is_empty() { grown = logs(net, &factory, json!([GRADUATED, list]), past.iter().map(|p| p.1).min().unwrap_or(0), head)?.len() } }

    // ---------- the checks ----------
    let mut vals = serde_json::Map::new(); macro_rules! val { ($k:expr, $v:expr) => { { vals.insert($k.to_string(), json!($v)); } } }
    let label = |k: &str| match k { "pool" => "pool", "burn" => "burn", "locked" => "exchange", _ => "" };
    let cluster_of = |w: &str| clusters.iter().find(|c| c.1.iter().any(|x| x == w)).map(|c| c.0.clone()).or_else(|| team.contains(w).then(|| deployer.clone()));
    let hargs = json!({"supply": supply, "top": 10, "holders": holders.iter().map(|h| { let mut o = json!({"address": h.0, "balance": h.1}); if !label(h.2).is_empty() { o["label"] = json!(label(h.2)) } if let Some(c) = cluster_of(&h.0) { o["funded_by"] = json!(c) } o }).collect::<Vec<_>>(), "rules": {"max_wallet": rules.max_wallet, "max_cluster": rules.max_linked, "max_top": rules.max_top}});
    let hm = tools::holder_map(&hargs)?; let big = f(&hm["largest"]["pct"]); let bw = low(&hm["largest"]["address"]); val!("wallet", big);
    add("wallet", Some(big <= rules.max_wallet), "Largest wallet", if bw.is_empty() { "no wallet holds it".into() } else { format!("{} holds {}{}", short(&bw), pct(big), if bw == deployer { ", and it is the deployer" } else if team.contains(&bw) { ", and it is linked to the deployer" } else { "" }) }, vec![bw]);
    let top = f(&hm["top_pct"]); val!("top", top); add("top", Some(top <= rules.max_top), "Top 10 wallets", format!("{} together, out of {} holders", pct(top), t["holders_count"].as_str().unwrap_or("?")), vec![]);
    let groups: Vec<J> = hm["clusters"].as_array().cloned().unwrap_or_default(); let lp = groups.first().map_or(0.0, |c| f(&c["pct"])); if unread <= look.len() / 3 { val!("linked", lp) }
    add("linked", if unread > look.len() / 3 { None } else { Some(lp <= rules.max_linked) }, "Linked wallets", if lp > 0.0 { let c = &groups[0]; format!("{} hold {} and share the same origin, {}", many(f(&c["wallets"]) as usize, "wallet"), pct(lp), short(c["funded_by"].as_str().unwrap_or("?"))) } else { format!("none among the {} largest", many(look.len(), "wallet")) }, groups.first().and_then(|c| c["addresses"].as_array()).into_iter().flatten().filter_map(|a| a.as_str().map(String::from)).collect());
    if pons {
        let dep_buy = early.get(&deployer).cloned().unwrap_or(0.0); let team_buy: f64 = team.iter().filter_map(|w| early.get(w)).sum(); let all = share(dep_buy + team_buy); val!("launch", all); let mut s = vec![if dep_buy > 0.0 { format!("the deployer bought {}", pct(share(dep_buy))) } else { "the deployer did not buy".into() }];
        if !exempt.is_empty() { s.push(format!("its launch transaction exempts {} from the snipe tax", many(exempt.len(), "other wallet"))) }
        if team_buy > 0.0 { let n = team.iter().filter(|w| early.contains_key(*w)).count(); let gone = team.iter().filter(|w| early.contains_key(*w)).map(|w| (early[w] - left.get(w).cloned().unwrap_or(0.0)).max(0.0)).sum::<f64>(); s.push(format!("{} linked to it bought {} in the first seconds{}", many(n, "wallet"), pct(share(team_buy)), if gone > 0.99 * team_buy { format!(", and {} none of it left", if n == 1 { "has" } else { "have" }) } else if gone > 0.05 * team_buy { format!(", and {} of that is gone", pct(100.0 * gone / team_buy)) } else { format!(", and still {} it", if n == 1 { "holds" } else { "hold" }) })) }
        if !same.is_empty() { s.push(format!("{} got {} first money in the same seconds as the deployer", many(same.len(), "wallet"), if same.len() == 1 { "its" } else { "their" })) }
        add("launch", Some(all <= rules.max_launch), "The launch", s.join("; "), std::iter::once(deployer.clone()).chain(team.iter().cloned()).collect());
    } else { add("launch", None, "The launch", "this token was not launched on Pons, so the first buys were not read".into(), vec![deployer.clone()]) }
    add("deployer", None, "The deployer now", format!("{} holds {}{}", short(&deployer), pct(share(now_dep)), if team.is_empty() { String::new() } else { format!(", the wallets linked to it {}", pct(share(now_team))) }), vec![deployer.clone()]);
    let mut largs = J::Null;
    match (liq, mcap) {
        (Some(l), Some(m)) => { largs = json!({"market_cap_usd": m, "pools": [{"dex": "Uniswap V4", "liquidity_usd": l, "locked_pct": locked.unwrap_or(0.0)}], "rules": {"min_ratio": rules.min_ratio, "min_locked": rules.min_locked}}); let r = 100.0 * l / m; val!("liquidity", r); add("liquidity", Some(r >= rules.min_ratio), "Liquidity", format!("{}, {} of a {} market cap", usd(l), pct(r), usd(m)), vec![]) }
        _ => add("liquidity", None, "Liquidity", match progress { Some(p) => format!("still on the launch curve, {} of the way to its pool", pct(p)), None if pons && grad.is_none() => "still on the launch curve".into(), _ => "this pool was not read".into() }, vec![]),
    }
    if let Some(l) = locked { val!("locked", l) } if pons { val!("launches", past.len()) }
    match locked { Some(l) => add("locked", Some(l >= rules.min_locked), "Liquidity lock", if l > 0.0 { "locked for good in Pons' locker: nobody can pull it".into() } else { "not locked: whoever holds the position can pull it".into() }, vec![]), None => add("locked", None, "Liquidity lock", if pons { "Pons locks it for good when the token leaves the curve".into() } else { "not read".into() }, vec![]) }
    if pons { add("launches", Some(past.len() as f64 <= rules.max_launches), "Earlier tokens", if past.is_empty() { "the first token this wallet launched on Pons".into() } else { format!("this wallet launched {} on Pons, {grown} of them left the curve", many(past.len(), "other token")) }, past.iter().rev().take(10).map(|p| p.0.clone()).collect()) } else { add("launches", None, "Earlier tokens", "not read for a token launched elsewhere".into(), vec![]) }
    add("contract", Some(info["is_verified"].as_bool() == Some(true)), "Contract", if info["is_verified"].as_bool() == Some(true) { format!("source verified{}", if pons { ", the standard Pons token" } else { "" }) } else { "the source is not verified: nobody can read what it does".into() }, vec![]);

    let mut data = serde_json::Map::new(); data.insert("holder_map".into(), hargs); if !largs.is_null() { data.insert("liquidity_check".into(), largs); } data.insert("deployer_trace".into(), json!({"deployer": deployer, "launches": past.iter().map(|p| json!({"token": p.0})).collect::<Vec<_>>(), "rules": {"max_launches": rules.max_launches}}));
    let facts = json!({"values": vals, "supply": supply, "burned_pct": share(burned), "holders": f(&t["holders_count"]), "price_usd": price, "market_cap_usd": mcap, "liquidity_usd": liq, "locked_pct": locked, "curve_pct": progress, "pool": pool, "deployer": deployer, "launched_at": born, "on_pons": pons, "graduated": grad.is_some(), "exempt": exempt, "linked": team, "first_buys": early.iter().map(|(w, b)| json!({"wallet": w, "pct": share(*b)})).collect::<Vec<_>>(), "past": past.len(),
        "map": holders.iter().take(30).map(|h| json!({"address": h.0, "pct": share(h.1), "kind": if h.0 == deployer { "deployer" } else if team.contains(&h.0) { "linked" } else { h.2 }, "name": h.3})).collect::<Vec<_>>()});
    Ok(Report { address: token, name, symbol, facts, checks, data })
}

/// The public node and the public explorer, politely: a pause between calls, and a wait when asked to.
#[cfg(feature = "net")]
pub struct Http { pub explorer: String, pub node: String, http: ureq::Agent, /** PYTHIA_RECORD=file keeps every answer, one per line, so that a wrong report can be looked into */ record: Option<std::path::PathBuf> }
#[cfg(feature = "net")]
impl Http {
    fn keep(&self, q: String, a: &J) { use std::io::Write; if let Some(p) = &self.record { if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) { writeln!(f, "{}", json!({"q": q, "a": a})).ok(); } } }
}
#[cfg(feature = "net")]
impl Default for Http { fn default() -> Http { let v = |k: &str, d: &str| std::env::var(k).ok().filter(|s| !s.is_empty()).unwrap_or_else(|| d.into()); Http { explorer: v("PYTHIA_EXPLORER", "https://robinhoodchain.blockscout.com"), node: v("PYTHIA_RPC", "https://rpc.mainnet.chain.robinhood.com"), http: ureq::AgentBuilder::new().timeout(std::time::Duration::from_secs(20)).build(), record: std::env::var_os("PYTHIA_RECORD").filter(|s| !s.is_empty()).map(Into::into) } } }
#[cfg(feature = "net")]
impl Net for Http {
    fn api(&self, path: &str) -> Res<J> {
        for n in 0..4 {
            match self.http.get(&format!("{}/api/v2{path}", self.explorer)).call() {
                Ok(r) => { let j: J = r.into_string().map_err(|e| e.to_string()).and_then(|s| serde_json::from_str(&s).map_err(|_| "the explorer sent something that is not JSON".into()))?; self.keep(format!("api {path}"), &j); return Ok(j) }
                Err(ureq::Error::Status(429, r)) => { let ms = r.header("x-ratelimit-reset").and_then(|x| x.parse::<u64>().ok()).unwrap_or(2000 << n); if ms > 150_000 || n == 3 { return Err(format!("The explorer asks to wait {} minutes. Try again then", ms / 60_000 + 1)) } std::thread::sleep(std::time::Duration::from_millis(ms.max(500))) }
                Err(ureq::Error::Status(c, _)) if c >= 500 && n < 3 => std::thread::sleep(std::time::Duration::from_millis(800 << n)), Err(ureq::Error::Status(c, _)) => return Err(format!("the explorer answered {c}")),
                Err(e) if n == 3 => return Err(format!("The explorer could not be reached: {e}")), Err(_) => std::thread::sleep(std::time::Duration::from_millis(800 << n)),
            }
        }
        Err("The explorer does not answer".into())
    }
    fn rpc(&self, method: &str, params: J) -> Res<J> {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": &params}).to_string();
        for n in 0..4 {
            match self.http.post(&self.node).set("Content-Type", "application/json").send_string(&body) {
                Ok(r) | Err(ureq::Error::Status(400, r)) => { let v: J = r.into_string().ok().and_then(|s| serde_json::from_str(&s).ok()).ok_or("the node sent something that is not JSON")?; if !v["error"].is_null() { return Err(format!("{method}: {}", v["error"]["message"].as_str().unwrap_or("refused"))) } self.keep(format!("rpc {method} {params}"), &v["result"]); return Ok(v["result"].clone()) }
                Err(e) if n == 3 => return Err(format!("The node could not be reached: {e}")), Err(_) => std::thread::sleep(std::time::Duration::from_millis(600 << n)),
            }
        }
        Err("The node does not answer".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const T: &str = "0x7070707070707070707070707070707070707070"; const D: &str = "0xdddddddddddddddddddddddddddddddddddddddd"; const A: &str = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"; const B: &str = "0x1111111111111111111111111111111111111111"; const C: &str = "0x2222222222222222222222222222222222222222";
    const FAC: &str = "0xfafafafafafafafafafafafafafafafafafafafa"; const CUR: &str = "0xcccccccccccccccccccccccccccccccccccccccc"; const PM: &str = "0xbebebebebebebebebebebebebebebebebebebebe"; const SMALL: &str = "0x3333333333333333333333333333333333333333"; const BUSY: &str = "0x4444444444444444444444444444444444444444";
    /// A chain of a few answers, in the shape the real ones have.
    struct Fake { graduated: bool }
    fn w(x: f64) -> String { format!("{:064x}", x as u128) } fn e(x: f64) -> String { format!("{}", (x * 1e18) as u128) }
    impl Net for Fake {
        fn api(&self, p: &str) -> Res<J> {
            let h = |a: &str, v: f64, name: &str| json!({"address": {"hash": a, "is_contract": !name.is_empty(), "name": name, "implementations": []}, "value": e(v)});
            Ok(if p == format!("/tokens/{T}") { json!({"type": "ERC-20", "decimals": "18", "total_supply": e(1e9), "name": "Test", "symbol": "TST", "holders_count": "5", "burned_supply": e(1e7)}) }
            else if p == format!("/addresses/{T}") { json!({"creation_transaction_hash": "0xlaunch", "is_verified": true}) }
            else if p.ends_with("/holders") { json!({"items": [h(PM, 2e8, "PoolManager"), h(B, 7e7, ""), h(C, 5e7, ""), h("0x000000000000000000000000000000000000dEaD", 1e7, "")]}) }
            else if p == "/stats" { json!({"coin_price": "2000"}) }
            else if p.ends_with("/counters") { json!({"transactions_count": if p.contains(BUSY) { "900000" } else { "12" }}) }
            else if p.contains("/transactions?") { let a = &p[11..53]; let (from, t) = match a { D => (BUSY, "2026-01-02T03:04:05.000000Z"), A => (BUSY, "2026-01-02T03:04:05.000000Z"), _ => (SMALL, "2026-01-01T10:00:00.000000Z") }; json!({"items": [{"from": {"hash": from}, "to": {"hash": a}, "value": "60000000000000000", "timestamp": t}]}) }
            else { return Err(format!("no {p}")) })
        }
        fn rpc(&self, m: &str, p: J) -> Res<J> {
            let l = |a: &str, t: Vec<String>, d: String| json!({"address": a, "topics": t, "data": format!("0x{d}"), "blockNumber": "0x64", "transactionHash": "0xgrad"});
            Ok(match m {
                "eth_blockNumber" => json!("0x3e8"), "eth_getBlockByNumber" => json!({"timestamp": "0x6b000000"}), "eth_getBalance" => json!(format!("0x{:x}", 2_100_000_000_000_000_000u128)),
                "eth_getTransactionReceipt" if p[0] == "0xlaunch" => json!({"from": D, "blockNumber": "0x64", "logs": [l(FAC, vec![LAUNCHED.into(), pad(T), pad(CUR), pad(D)], w(0.0) + &w(0.0) + &w(4.2e18)), l(CUR, vec![EXEMPTED.into(), pad(D)], String::new()), l(CUR, vec![EXEMPTED.into(), pad(A)], String::new())]}),
                "eth_getTransactionReceipt" => json!({"logs": [l(PM, vec![POOL.into(), format!("0x{:064x}", 7), pad(ZERO), pad(T)], String::new()), l(B, vec![LOCKED.into(), pad(T), pad("0x1")], String::new())]}),
                "eth_getLogs" => match (p[0]["topics"][0].as_str().unwrap(), low(&p[0]["address"]).as_str()) {
                    (CURVE_BUY, CUR) => json!([l(CUR, vec![CURVE_BUY.into(), pad(B), pad(D)], w(1e16) + &w(1e25)), l(CUR, vec![CURVE_BUY.into(), pad(B), pad(A)], w(1e16) + &w(6e25))]),
                    (GRADUATED, FAC) if self.graduated && !p[0]["topics"][1].is_array() => json!([l(FAC, vec![GRADUATED.into(), pad(T)], String::new())]),
                    (LAUNCHED, FAC) => json!([l(FAC, vec![LAUNCHED.into(), pad(T), pad(CUR), pad(D)], String::new())]), _ => json!([]) },
                "eth_call" => { let d = p[0]["data"].as_str().unwrap(); if d.starts_with("0x70a08231") { json!("0x0") } else if d.ends_with('0') && d.len() < 10 { json!("0x") } else if d.starts_with("0x1e2eaeaf") { // the slot, then the depth three further
                    let mut k = vec![0u8; 31]; k.push(7); k.extend([0u8; 31]); k.push(6); if d.ends_with(&tohex(&keccak(&k))) { json!(format!("0x{:064x}", (10_000f64 * 2f64.powi(96)) as u128)) } else { json!(format!("0x{:064x}", 4e22 as u128)) } } else { json!("0x0") } }
                _ => return Err(m.into()),
            })
        }
    }
    #[test]
    fn insiders_are_found_and_busy_wallets_link_nobody() {
        let r = check(&Fake { graduated: true }, &format!("look https://x.y/token/{T}?a=1"), &Rules::default(), &mut |_| {}).unwrap(); let c = |id: &str| r.checks.iter().find(|c| c.id == id).unwrap().clone(); println!("{}{}", r.text(), r.verdict());
        assert_eq!(c("wallet").ok, Some(false)); assert!(c("wallet").text.contains("7.00%")); // the pool and the burnt tokens are not wallets
        assert_eq!(c("linked").ok, Some(false)); assert!(c("linked").text.contains("2 wallets hold 12.0%"), "{}", c("linked").text); // B and C, funded by the same small wallet
        assert_eq!(c("launch").ok, Some(false)); assert!(c("launch").text.contains("exempts 1 other wallet") && c("launch").text.contains("bought 6.00%") && c("launch").text.contains("none of it left") && c("launch").text.contains("same seconds"), "{}", c("launch").text);
        assert_eq!(c("locked").ok, Some(true)); assert_eq!(c("launches").ok, Some(true)); assert_eq!(c("contract").ok, Some(true));
        // depth 4e22 at 10,000 tokens to the square root: 4 ether on one side, 1e8 tokens to the ether
        assert!((r.facts["liquidity_usd"].as_f64().unwrap() - 16000.0).abs() < 1.0 && (r.facts["market_cap_usd"].as_f64().unwrap() - 19800.0).abs() < 5.0, "{}", r.facts); assert_eq!(r.facts["linked"], json!([A]));
    }
    #[test]
    fn on_the_curve_nothing_is_guessed() {
        let mut rules = Rules::default(); rules.set("wallet", 8.0).unwrap(); let r = check(&Fake { graduated: false }, T, &rules, &mut |_| {}).unwrap(); let c = |id: &str| r.checks.iter().find(|c| c.id == id).unwrap().clone();
        assert_eq!(c("wallet").ok, Some(true)); assert_eq!(c("liquidity").ok, None); assert!(c("liquidity").text.contains("50.0% of the way")); assert_eq!(c("locked").ok, None); assert!(r.verdict().contains("could not be checked")); assert_eq!(c("deployer").state(), "note");
        assert_eq!(Rules::from_json(&rules.to_json()), rules); assert!(check(&Fake { graduated: false }, "hello", &rules, &mut |_| {}).is_err()); assert_eq!(when("2026-12-25T00:00:00.000000Z"), Some(1798156800));
    }
}
