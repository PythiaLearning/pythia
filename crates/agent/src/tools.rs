//! Deterministic tools for token research. Each takes JSON and returns JSON, with no network and
//! no randomness, so the same data always gives the same verdict and every number can be checked.
//! Fetching the data (RPC nodes, indexers) is a separate layer; these functions only compute.
use crate::Res;
use serde_json::{json, Map, Value as J};
use std::collections::BTreeMap;

pub struct Tool { pub name: &'static str, pub description: &'static str, pub parameters: fn() -> J, pub run: fn(&J) -> Res<J> }

/// Every tool, in the order the model sees them.
pub fn all() -> Vec<Tool> {
    vec![
        Tool { name: "holder_map", description: "Concentration of a token's holders: share of the top wallets, the largest single wallet, and clusters of wallets funded by the same source.", parameters: holder_params, run: holder_map },
        Tool { name: "liquidity_check", description: "Liquidity of a token's pools against its market cap, how much of it is locked, and when the first lock ends.", parameters: liquidity_params, run: liquidity_check },
        Tool { name: "deployer_trace", description: "Track record of the wallet that deployed a token: how many tokens it launched and how many lost their liquidity or most of their value.", parameters: deployer_params, run: deployer_trace },
        Tool { name: "flow_scan", description: "Net token flows of watched wallets over a time window, and the largest single moves.", parameters: flow_params, run: flow_scan },
    ]
}

/// Tool definitions in the format chat templates take (`tools` in Transformers).
pub fn specs() -> J {
    J::Array(all().iter().map(|t| json!({"type": "function", "function": {"name": t.name, "description": t.description, "parameters": (t.parameters)()}})).collect())
}

pub fn call(name: &str, args: &J) -> Res<J> {
    let t = all().into_iter().find(|t| t.name == name).ok_or_else(|| format!("unknown tool {name}"))?;
    (t.run)(args)
}

// ---------- helpers ----------

fn num(v: &J) -> Option<f64> { v.as_f64().or_else(|| v.as_str().and_then(|s| s.replace('_', "").parse().ok())) }
fn field<'a>(a: &'a J, k: &str) -> Res<&'a J> { a.get(k).filter(|v| !v.is_null()).ok_or_else(|| format!("missing \"{k}\"")) }
fn list<'a>(a: &'a J, k: &str) -> Res<&'a Vec<J>> { field(a, k)?.as_array().ok_or_else(|| format!("\"{k}\" must be a list")) }
fn round(x: f64, d: i32) -> f64 { let p = 10f64.powi(d); (x * p).round() / p }
fn rule(a: &J, k: &str, d: f64) -> f64 { a.get("rules").and_then(|r| r.get(k)).and_then(num).unwrap_or(d) }

// ---------- holder_map ----------

fn holder_params() -> J {
    json!({"type": "object", "properties": {
        "supply": {"type": "number", "description": "Total supply, in the same units as the balances"},
        "holders": {"type": "array", "description": "Wallets with their balance and, when known, the wallet that first funded them", "items": {"type": "object", "properties": {"address": {"type": "string"}, "balance": {"type": "number"}, "funded_by": {"type": "string"}, "label": {"type": "string", "description": "pool, burn, exchange or team, when known"}}, "required": ["address", "balance"]}},
        "top": {"type": "integer", "description": "How many of the largest wallets to sum", "default": 10},
        "rules": {"type": "object", "description": "Thresholds in percent: max_wallet (default 5), max_cluster (20), max_top (30)"}
    }, "required": ["supply", "holders"]})
}

pub fn holder_map(a: &J) -> Res<J> {
    let supply = num(field(a, "supply")?).filter(|s| *s > 0.0).ok_or("\"supply\" must be a positive number")?;
    let top = a.get("top").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
    // pools, burn addresses and exchanges hold tokens for everyone: they are reported, not counted as owners
    let mut owners: Vec<(String, f64, Option<String>)> = vec![]; let mut excluded = Map::new();
    for h in list(a, "holders")? {
        let addr = h["address"].as_str().ok_or("a holder has no address")?.to_string();
        let bal = num(&h["balance"]).ok_or_else(|| format!("{addr}: balance is not a number"))?;
        match h["label"].as_str() {
            Some(l @ ("pool" | "burn" | "exchange")) => { excluded.insert(addr, json!({"label": l, "pct": round(100.0 * bal / supply, 2)})); }
            _ => owners.push((addr, bal, h["funded_by"].as_str().map(|s| s.to_string()))),
        }
    }
    owners.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |b: f64| round(100.0 * b / supply, 2);
    let top_sum: f64 = owners.iter().take(top).map(|o| o.1).sum();
    let hhi: f64 = owners.iter().map(|o| (100.0 * o.1 / supply).powi(2)).sum();
    // wallets funded by the same source act as one holder
    let mut groups: BTreeMap<String, Vec<(String, f64)>> = BTreeMap::new();
    for (addr, bal, f) in &owners { if let Some(f) = f { groups.entry(f.clone()).or_default().push((addr.clone(), *bal)) } }
    let mut clusters: Vec<J> = groups.into_iter().filter(|(_, w)| w.len() >= 2).map(|(f, w)| {
        let s: f64 = w.iter().map(|x| x.1).sum(); json!({"funded_by": f, "wallets": w.len(), "pct": pct(s), "addresses": w.iter().map(|x| x.0.clone()).collect::<Vec<_>>()})
    }).collect();
    clusters.sort_by(|x, y| y["pct"].as_f64().partial_cmp(&x["pct"].as_f64()).unwrap_or(std::cmp::Ordering::Equal));
    let largest = owners.first().map(|o| json!({"address": o.0, "pct": pct(o.1)})).unwrap_or(J::Null);
    let mut flags = vec![];
    let (mw, mc, mt) = (rule(a, "max_wallet", 5.0), rule(a, "max_cluster", 20.0), rule(a, "max_top", 30.0));
    if let Some(p) = largest["pct"].as_f64() { if p > mw { flags.push(format!("one wallet holds {p}%, above the {mw}% rule")) } }
    if let Some(c) = clusters.first() { let p = c["pct"].as_f64().unwrap_or(0.0); if p > mc { flags.push(format!("{} wallets funded by {} hold {p}%, above the {mc}% rule", c["wallets"], c["funded_by"].as_str().unwrap_or("?"))) } }
    if pct(top_sum) > mt { flags.push(format!("the top {top} hold {}%, above the {mt}% rule", pct(top_sum))) }
    Ok(json!({"holders_counted": owners.len(), "top": top, "top_pct": pct(top_sum), "largest": largest, "hhi": round(hhi, 1),
              "clusters": clusters, "excluded": excluded, "flags": flags, "pass": flags.is_empty()}))
}

// ---------- liquidity_check ----------

fn liquidity_params() -> J {
    json!({"type": "object", "properties": {
        "market_cap_usd": {"type": "number"},
        "pools": {"type": "array", "items": {"type": "object", "properties": {"dex": {"type": "string"}, "liquidity_usd": {"type": "number"}, "locked_pct": {"type": "number", "description": "Share of the pool's LP tokens that are locked or burnt"}, "unlock_at": {"type": "integer", "description": "Unix time the lock ends; absent if burnt"}}, "required": ["liquidity_usd"]}},
        "now": {"type": "integer", "description": "Unix time to measure the lock from"},
        "rules": {"type": "object", "description": "min_ratio in percent of market cap (default 5), min_locked percent (80), min_lock_days (30)"}
    }, "required": ["market_cap_usd", "pools"]})
}

pub fn liquidity_check(a: &J) -> Res<J> {
    let mcap = num(field(a, "market_cap_usd")?).filter(|m| *m > 0.0).ok_or("\"market_cap_usd\" must be a positive number")?;
    let now = a.get("now").and_then(|v| v.as_i64());
    let (mut total, mut locked, mut first_unlock) = (0.0, 0.0, None::<i64>);
    let mut pools = vec![];
    for p in list(a, "pools")? {
        let liq = num(&p["liquidity_usd"]).ok_or("a pool has no liquidity_usd")?; let lp = num(&p["locked_pct"]).unwrap_or(0.0).clamp(0.0, 100.0);
        total += liq; locked += liq * lp / 100.0;
        if lp > 0.0 { if let Some(u) = p["unlock_at"].as_i64() { first_unlock = Some(first_unlock.map_or(u, |f: i64| f.min(u))) } }
        pools.push(json!({"dex": p["dex"], "liquidity_usd": liq, "locked_pct": lp}));
    }
    let ratio = 100.0 * total / mcap; let locked_pct = if total > 0.0 { 100.0 * locked / total } else { 0.0 };
    let days = match (first_unlock, now) { (Some(u), Some(n)) => Some(round((u - n) as f64 / 86400.0, 1)), _ => None };
    let (mr, ml, md) = (rule(a, "min_ratio", 5.0), rule(a, "min_locked", 80.0), rule(a, "min_lock_days", 30.0));
    let mut flags = vec![];
    if ratio < mr { flags.push(format!("liquidity is {}% of market cap, under the {mr}% rule", round(ratio, 2))) }
    if locked_pct < ml { flags.push(format!("only {}% of the liquidity is locked, under the {ml}% rule", round(locked_pct, 1))) }
    if let Some(d) = days { if d < md { flags.push(if d <= 0.0 { "the liquidity lock has already ended".to_string() } else { format!("the first lock ends in {d} days, under the {md}-day rule") }) } }
    Ok(json!({"liquidity_usd": round(total, 2), "ratio_to_mcap_pct": round(ratio, 2), "locked_pct": round(locked_pct, 1), "first_unlock_in_days": days, "pools": pools, "flags": flags, "pass": flags.is_empty()}))
}

// ---------- deployer_trace ----------

fn deployer_params() -> J {
    json!({"type": "object", "properties": {
        "deployer": {"type": "string"},
        "launches": {"type": "array", "description": "Earlier tokens from the same wallet", "items": {"type": "object", "properties": {"token": {"type": "string"}, "launched_at": {"type": "integer"}, "peak_mcap_usd": {"type": "number"}, "current_mcap_usd": {"type": "number"}, "liquidity_removed": {"type": "boolean"}}, "required": ["token"]}},
        "rules": {"type": "object", "description": "max_launches (default 5), dead_below_pct of peak (5)"}
    }, "required": ["deployer", "launches"]})
}

pub fn deployer_trace(a: &J) -> Res<J> {
    let dep = field(a, "deployer")?.as_str().ok_or("\"deployer\" must be text")?;
    let dead_below = rule(a, "dead_below_pct", 5.0); let ls = list(a, "launches")?;
    let (mut pulled, mut dead, mut alive) = (vec![], vec![], vec![]);
    for l in ls {
        let t = l["token"].as_str().unwrap_or("?").to_string();
        if l["liquidity_removed"].as_bool() == Some(true) { pulled.push(t); continue }
        match (num(&l["peak_mcap_usd"]), num(&l["current_mcap_usd"])) {
            (Some(p), Some(c)) if p > 0.0 && 100.0 * c / p < dead_below => dead.push(t),
            _ => alive.push(t),
        }
    }
    let mut flags = vec![];
    if !pulled.is_empty() { flags.push(format!("{} earlier token(s) had their liquidity pulled", pulled.len())) }
    if ls.len() as f64 > rule(a, "max_launches", 5.0) { flags.push(format!("serial launcher: {} earlier tokens", ls.len())) }
    if !dead.is_empty() && dead.len() * 2 >= ls.len() { flags.push(format!("{} of {} earlier tokens lost more than {}% from their peak", dead.len(), ls.len(), 100.0 - dead_below)) }
    Ok(json!({"deployer": dep, "launches": ls.len(), "liquidity_pulled": pulled, "collapsed": dead, "still_alive": alive, "flags": flags, "pass": flags.is_empty()}))
}

// ---------- flow_scan ----------

fn flow_params() -> J {
    json!({"type": "object", "properties": {
        "transfers": {"type": "array", "items": {"type": "object", "properties": {"from": {"type": "string"}, "to": {"type": "string"}, "amount": {"type": "number"}, "ts": {"type": "integer"}}, "required": ["from", "to", "amount"]}},
        "watch": {"type": "array", "items": {"type": "string"}, "description": "Wallets to follow; all of them when absent"},
        "since": {"type": "integer"}, "until": {"type": "integer"},
        "pools": {"type": "array", "items": {"type": "string"}, "description": "Pool addresses: a transfer into a pool is a sell, out of it a buy"}
    }, "required": ["transfers"]})
}

pub fn flow_scan(a: &J) -> Res<J> {
    let since = a.get("since").and_then(|v| v.as_i64()).unwrap_or(i64::MIN); let until = a.get("until").and_then(|v| v.as_i64()).unwrap_or(i64::MAX);
    let watch: Option<Vec<String>> = a.get("watch").and_then(|w| w.as_array()).map(|w| w.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect());
    let pools: Vec<String> = a.get("pools").and_then(|w| w.as_array()).map(|w| w.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()).unwrap_or_default();
    let watched = |w: &str| watch.as_ref().map_or(!pools.iter().any(|p| p == w), |v| v.iter().any(|x| x == w));
    let mut net: BTreeMap<String, (f64, f64, f64)> = BTreeMap::new(); // received, sent, sold into pools
    let mut moves = vec![];
    for t in list(a, "transfers")? {
        let ts = t["ts"].as_i64().unwrap_or(0); if ts < since || ts > until { continue }
        let (f, to) = (t["from"].as_str().unwrap_or(""), t["to"].as_str().unwrap_or("")); let amt = num(&t["amount"]).ok_or("a transfer has no amount")?;
        if watched(to) { net.entry(to.into()).or_default().0 += amt }
        if watched(f) { let e = net.entry(f.into()).or_default(); e.1 += amt; if pools.iter().any(|p| p == to) { e.2 += amt } }
        if watched(f) || watched(to) { moves.push((amt, json!({"from": f, "to": to, "amount": amt, "ts": ts}))) }
    }
    moves.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut wallets: Vec<J> = net.into_iter().map(|(w, (r, s, sold))| json!({"wallet": w, "received": r, "sent": s, "net": r - s, "sold_to_pools": sold})).collect();
    wallets.sort_by(|x, y| x["net"].as_f64().partial_cmp(&y["net"].as_f64()).unwrap_or(std::cmp::Ordering::Equal));
    let sellers: Vec<J> = wallets.iter().filter(|w| w["sold_to_pools"].as_f64().unwrap_or(0.0) > 0.0).map(|w| w["wallet"].clone()).collect();
    Ok(json!({"wallets": wallets, "largest_moves": moves.into_iter().take(5).map(|m| m.1).collect::<Vec<_>>(), "selling": sellers}))
}
