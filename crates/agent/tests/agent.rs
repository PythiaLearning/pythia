use pythia_agent::{calls, memory::{Kind, Memory}, run::{Agent, Event}, tools};
use pythia_core::{chat::ChatTemplate, train::Data, Tokenizer};
use serde_json::{json, Value as J};

fn tok() -> Tokenizer { Tokenizer::from_json(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../learn/base-3m/tokenizer.json")).unwrap()).unwrap() }

// a ChatML template with tools, in the style of Qwen 2.5 (written for this test)
const TPL: &str = r#"{%- if tools %}<|im_start|>system
{{ messages[0].content }}

# Tools
<tools>{% for t in tools %}
{{ t | tojson }}{% endfor %}
</tools><|im_end|>
{% endif %}{%- for m in messages %}{%- if m.role == 'system' and tools %}{%- elif m.role == 'assistant' and m.tool_calls %}<|im_start|>assistant
{% if m.content %}{{ m.content }}
{% endif %}{% for c in m.tool_calls %}<tool_call>
{"name": "{{ c.function.name }}", "arguments": {{ c.function.arguments | tojson }}}
</tool_call>{% endfor %}<|im_end|>
{% elif m.role == 'tool' %}<|im_start|>user
<tool_response>
{{ m.content }}
</tool_response><|im_end|>
{% else %}<|im_start|>{{ m.role }}
{{ m.content }}<|im_end|>
{% endif %}{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant
{% endif %}"#;

fn holders() -> J {
    json!({"supply": 1_000_000, "holders": [
        {"address": "pool", "balance": 400_000, "label": "pool"},
        {"address": "a1", "balance": 120_000, "funded_by": "dev"}, {"address": "a2", "balance": 110_000, "funded_by": "dev"},
        {"address": "a3", "balance": 80_000, "funded_by": "dev"}, {"address": "b1", "balance": 40_000, "funded_by": "cex"},
        {"address": "c1", "balance": 30_000}, {"address": "c2", "balance": 20_000}]})
}

#[test]
fn holder_map_counts_clusters_and_excludes_pools() {
    let r = tools::call("holder_map", &holders()).unwrap();
    assert_eq!(r["holders_counted"], 6);
    assert_eq!(r["largest"]["pct"], 12.0);
    assert_eq!(r["clusters"][0]["funded_by"], "dev"); assert_eq!(r["clusters"][0]["wallets"], 3); assert_eq!(r["clusters"][0]["pct"], 31.0);
    assert_eq!(r["excluded"]["pool"]["pct"], 40.0);
    assert_eq!(r["top_pct"], 40.0); // 12 + 11 + 8 + 4 + 3 + 2
    assert_eq!(r["pass"], false);
    let f: Vec<String> = r["flags"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
    assert!(f.iter().any(|x| x.contains("3 wallets funded by dev hold 31%")), "{f:?}");
    // the user's own thresholds replace the defaults
    let mut h = holders(); h["rules"] = json!({"max_wallet": 15, "max_cluster": 35, "max_top": 50});
    assert_eq!(tools::call("holder_map", &h).unwrap()["pass"], true);
}

#[test]
fn liquidity_and_deployer_and_flows() {
    let l = tools::call("liquidity_check", &json!({"market_cap_usd": 500_000, "now": 1_000_000,
        "pools": [{"dex": "uni", "liquidity_usd": 15_000, "locked_pct": 100, "unlock_at": 1_000_000 + 10 * 86400}, {"dex": "pan", "liquidity_usd": 5_000, "locked_pct": 0}]})).unwrap();
    assert_eq!(l["liquidity_usd"], 20000.0); assert_eq!(l["ratio_to_mcap_pct"], 4.0); assert_eq!(l["locked_pct"], 75.0); assert_eq!(l["first_unlock_in_days"], 10.0);
    assert_eq!(l["flags"].as_array().unwrap().len(), 3);

    let d = tools::call("deployer_trace", &json!({"deployer": "dev", "launches": [
        {"token": "t1", "liquidity_removed": true}, {"token": "t2", "peak_mcap_usd": 1e6, "current_mcap_usd": 2e4},
        {"token": "t3", "peak_mcap_usd": 1e5, "current_mcap_usd": 9e4}, {"token": "t4", "peak_mcap_usd": 5e5, "current_mcap_usd": 1e3}]})).unwrap();
    assert_eq!(d["liquidity_pulled"], json!(["t1"])); assert_eq!(d["collapsed"], json!(["t2", "t4"])); assert_eq!(d["still_alive"], json!(["t3"]));
    assert_eq!(d["pass"], false);

    let f = tools::call("flow_scan", &json!({"pools": ["pool"], "watch": ["a1", "a2"], "transfers": [
        {"from": "pool", "to": "a1", "amount": 100, "ts": 1}, {"from": "a1", "to": "pool", "amount": 60, "ts": 2},
        {"from": "a2", "to": "a1", "amount": 5, "ts": 3}, {"from": "x", "to": "y", "amount": 999, "ts": 4}]})).unwrap();
    assert_eq!(f["wallets"][0]["wallet"], "a2"); assert_eq!(f["wallets"][0]["net"], -5.0);
    assert_eq!(f["wallets"][1]["net"], 45.0); assert_eq!(f["selling"], json!(["a1"])); assert_eq!(f["largest_moves"][0]["amount"], 100.0);
    assert!(tools::call("holder_map", &json!({"holders": []})).unwrap_err().contains("supply"));
}

#[test]
fn parse_calls_in_every_format() {
    let q = "I'll check.\n<tool_call>\n{\"name\": \"holder_map\", \"arguments\": {\"top\": 20}}\n</tool_call>\n<tool_call>\n{\"name\": \"liquidity_check\", \"arguments\": \"{\\\"now\\\": 5}\"}\n</tool_call>";
    let c = calls::parse(q);
    assert_eq!(c.len(), 2); assert_eq!(c[0].name, "holder_map"); assert_eq!(c[0].arguments, json!({"top": 20})); assert_eq!(c[1].arguments, json!({"now": 5}));
    let m = calls::parse("[TOOL_CALLS] [{\"name\": \"deployer_trace\", \"arguments\": {\"deployer\": \"0xab\"}}]");
    assert_eq!(m, vec![calls::Call { name: "deployer_trace".into(), arguments: json!({"deployer": "0xab"}) }]);
    let l = calls::parse("<|python_tag|>{\"name\": \"flow_scan\", \"parameters\": {\"since\": 1}}");
    assert_eq!(l[0].name, "flow_scan"); assert_eq!(l[0].arguments, json!({"since": 1}));
    assert!(calls::parse("Pass: three linked wallets hold 31%.").is_empty());
    assert!(calls::parse("{\"verdict\": \"pass\"}").is_empty());
}

#[test]
fn memory_keeps_rules_and_recalls_by_words() {
    let p = std::env::temp_dir().join(format!("pythia-mem-{}.jsonl", std::process::id())); std::fs::remove_file(&p).ok();
    let mut m = Memory::open(&p).unwrap();
    m.add(Kind::Rule, "Pass when linked wallets hold more than 20%").unwrap();
    m.add(Kind::Verdict, "PEPE2 passed: deployer pulled liquidity twice before").unwrap();
    m.add(Kind::Verdict, "ORCA looked fine: liquidity locked for a year").unwrap();
    let m2 = Memory::open(&p).unwrap(); // read back from disk
    assert_eq!(m2.rules().len(), 1);
    assert_eq!(m2.recall("did this deployer pull liquidity before?", 1)[0].text, "PEPE2 passed: deployer pulled liquidity twice before");
    assert!(m2.context("deployer liquidity").contains("Pass when linked wallets hold more than 20%"));
    std::fs::remove_file(&p).ok();
}

#[test]
fn the_loop_runs_tools_and_its_transcript_trains_only_the_agent() {
    let tok = tok(); let tpl = ChatTemplate::new(TPL, "", "<|im_end|>").unwrap();
    let mut agent = Agent::new(&tpl, &tok, &[]);
    agent.data.insert("holder_map".into(), holders());
    let mut mem = Memory::default(); mem.add(Kind::Rule, "Pass when linked wallets hold more than 20%").unwrap();
    // a scripted model: first a tool call, then an answer that uses the tool's numbers
    let script = ["<tool_call>\n{\"name\": \"holder_map\", \"arguments\": {\"top\": 10}}\n</tool_call><|im_end|>",
                  "Pass. Three wallets funded by dev hold 31%, over your 20% rule.<|im_end|>"];
    let mut step = 0; let mut prompts = vec![]; let mut seen = vec![];
    let t = agent.run("Check this token", &mem, |ids, _stop| { prompts.push(tok.decode(ids, false)); let s = script[step]; step += 1; Ok(tok.encode(s, false)) },
        |e| match e { Event::Call(c) => seen.push(format!("call {}", c.name)), Event::Result(n, r) => seen.push(format!("result {n} {}", r["clusters"][0]["pct"])), _ => {} }).unwrap();
    assert_eq!(seen, vec!["call holder_map", "result holder_map 31.0"]);
    assert_eq!(t.answer, "Pass. Three wallets funded by dev hold 31%, over your 20% rule."); assert_eq!(t.calls, 1);
    assert!(prompts[0].contains("Pass when linked wallets hold more than 20%"), "the user's rule is in the prompt");
    assert!(prompts[0].contains("\"name\": \"holder_map\""), "the tool definitions are in the prompt");
    assert!(prompts[1].contains("<tool_response>") && prompts[1].contains("\"pct\":31.0"), "the tool result is fed back");
    // the transcript is a training example: the tool call and the answer are trained, the tool output is not
    let d = Data::from_chat_jsonl(&tok, &tpl, &t.to_jsonl(), 0.0).unwrap();
    let all: Vec<u32> = d.train.iter().chain(&d.val).cloned().collect(); let mask: Vec<bool> = d.train_mask.iter().chain(&d.val_mask).cloned().collect();
    let trained: Vec<u32> = all.iter().zip(&mask).filter(|x| *x.1).map(|x| *x.0).collect();
    let tt = tok.decode(&trained, false);
    assert!(tt.contains("\"name\": \"holder_map\"") && tt.contains("Pass. Three wallets funded by dev hold 31%"), "{tt}");
    assert!(!tt.contains("tool_response") && !tt.contains("Check this token") && !tt.contains("funded_by"), "{tt}");
}
