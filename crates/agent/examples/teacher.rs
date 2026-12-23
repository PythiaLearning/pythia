//! Writes example investigations for training the agent: random but coherent token data, the tool
//! calls an analyst makes, the tools' real output, and a verdict written from that output by fixed
//! rules. Fine-tuning on these teaches a model the shape of the work (call the tools, then decide);
//! the user's own saved runs (`pythia agent --save`) then teach it their judgement.
//!
//!   cargo run --release -p pythia-agent --example teacher -- 300 > investigations.jsonl
//!   cargo run --release -p pythia-agent --example teacher -- data 7 > token.json   # one token's data, for `pythia agent --data`
use pythia_agent::{run::SYSTEM, tools};
use serde_json::{json, Value as J};

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 >> 11) as f64 / (1u64 << 53) as f64 }
    fn range(&mut self, a: f64, b: f64) -> f64 { a + (b - a) * self.f() }
    fn pick<'a>(&mut self, v: &[&'a str]) -> &'a str { v[(self.f() * v.len() as f64) as usize % v.len()] }
}
fn addr(r: &mut Rng) -> String { format!("0x{:08x}", (r.f() * 4e9) as u64) }

fn token_data(r: &mut Rng) -> J {
    let supply = 1e9; let mut left = supply; let mut holders = vec![];
    let pool = supply * r.range(0.15, 0.55); left -= pool; holders.push(json!({"address": addr(r), "balance": pool.round(), "label": "pool"}));
    if r.f() < 0.5 { // a cluster funded by one wallet
        let dev = addr(r); let n = 2 + (r.f() * 3.0) as usize; let share = supply * r.range(0.04, 0.4);
        for _ in 0..n { let b = share / n as f64 * r.range(0.7, 1.3); left -= b; holders.push(json!({"address": addr(r), "balance": b.round(), "funded_by": dev})) }
    }
    for _ in 0..12 { let b = left * r.range(0.002, 0.06); left -= b; holders.push(json!({"address": addr(r), "balance": b.round(), "funded_by": addr(r)})) }
    let mcap = r.range(5e4, 5e6); let now = 1_767_000_000i64;
    let locked = [0.0, 50.0, 100.0][(r.f() * 3.0) as usize % 3]; let unlock = now + (r.range(1.0, 365.0) * 86400.0) as i64;
    let pools = json!([{"dex": "main", "liquidity_usd": (mcap * r.range(0.01, 0.15)).round(), "locked_pct": locked, "unlock_at": unlock}]);
    let n = (r.f() * 9.0) as usize;
    let launches: Vec<J> = (0..n).map(|i| { let peak = r.range(1e4, 5e6); let cur = peak * r.range(0.0, 1.2);
        json!({"token": format!("T{i}"), "peak_mcap_usd": peak.round(), "current_mcap_usd": cur.round(), "liquidity_removed": r.f() < 0.15}) }).collect();
    json!({"holder_map": {"supply": supply, "holders": holders}, "liquidity_check": {"market_cap_usd": mcap.round(), "pools": pools, "now": now},
           "deployer_trace": {"deployer": addr(r), "launches": launches}})
}

fn merge(base: &J, over: &J) -> J { let mut m = base.as_object().cloned().unwrap_or_default(); for (k, v) in over.as_object().unwrap() { m.insert(k.clone(), v.clone()); } J::Object(m) }

fn verdict(h: &J, l: &J, d: &J) -> String {
    let flags: Vec<String> = [h, l, d].iter().flat_map(|r| r["flags"].as_array().cloned().unwrap_or_default()).filter_map(|f| f.as_str().map(|s| s.to_string())).collect();
    if flags.is_empty() {
        format!("Looks clean. The top {} wallets hold {}%, liquidity is {}% of market cap with {}% locked, and the deployer has no pulled launches.",
            h["top"], h["top_pct"], l["ratio_to_mcap_pct"], l["locked_pct"])
    } else {
        let mut s = format!("Pass. {}", flags[0]); if flags.len() > 1 { s += &format!("; and {}", flags[1]) } s + "."
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.first().map(|s| s.as_str()) == Some("data") { let mut r = Rng(a.get(1).and_then(|s| s.parse().ok()).unwrap_or(7) * 2654435761 + 1); println!("{}", serde_json::to_string_pretty(&token_data(&mut r)).unwrap()); return }
    let n: usize = a.first().and_then(|s| s.parse().ok()).unwrap_or(200); let mut r = Rng(0x9e3779b97f4a7c15);
    let asks = ["Check this token before I buy.", "Is this one safe to ape?", "Should I size in here?", "Quick check on this token please.", "Tu peux checker ce token ?", "Run the usual checks on this."];
    for _ in 0..n {
        let data = token_data(&mut r); let q = r.pick(&asks);
        let calls = [("holder_map", json!({"top": 10})), ("liquidity_check", json!({})), ("deployer_trace", json!({}))];
        let res: Vec<J> = calls.iter().map(|(t, args)| tools::call(t, &merge(&data[*t], args)).unwrap()).collect();
        let mut msgs = vec![json!({"role": "system", "content": SYSTEM}), json!({"role": "user", "content": q}),
            json!({"role": "assistant", "content": "", "tool_calls": calls.iter().map(|(t, args)| json!({"type": "function", "function": {"name": t, "arguments": args}})).collect::<Vec<_>>()})];
        for ((t, _), r) in calls.iter().zip(&res) { msgs.push(json!({"role": "tool", "name": t, "content": r.to_string()})) }
        msgs.push(json!({"role": "assistant", "content": verdict(&res[0], &res[1], &res[2])}));
        println!("{}", json!({"messages": msgs, "tools": tools::specs()}));
    }
}
