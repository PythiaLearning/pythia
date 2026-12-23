//! The agent loop: render the conversation with the model's chat template and the tool
//! definitions, let the model write, run any tool it calls, feed the result back, repeat until it
//! answers. The engine is passed in as a function, so the loop works the same on CPU and GPU.
use crate::{calls, memory::Memory, tools, Res};
use pythia_core::{chat::ChatTemplate, Tokenizer};
use serde_json::{json, Map, Value as J};

pub const SYSTEM: &str = "You are Pythia, a private research agent for crypto tokens. Use the tools for every number: never guess one. Check holders, liquidity and the deployer before giving a verdict. Answer in a few short sentences: the verdict first, then the facts that decide it.";

/// What happened during a run, for showing it live.
pub enum Event<'a> { Thinking(&'a str), Call(&'a calls::Call), Result(&'a str, &'a J), Answer(&'a str) }

pub struct Agent<'a> {
    pub tpl: &'a ChatTemplate, pub tok: &'a Tokenizer, pub stop: Vec<u32>, pub max_steps: usize, pub system: String,
    /// Data each tool works on until live data sources are wired in: tool name → arguments merged under the model's own.
    pub data: Map<String, J>,
}

/// A finished run: the whole conversation, in the format `pythia train` reads.
pub struct Transcript { pub messages: Vec<J>, pub answer: String, pub calls: usize }
impl Transcript {
    pub fn to_jsonl(&self) -> String { json!({"messages": self.messages, "tools": tools::specs()}).to_string() }
}

fn merge(base: Option<&J>, over: &J) -> J {
    let mut m = base.and_then(|b| b.as_object().cloned()).unwrap_or_default();
    if let Some(o) = over.as_object() { for (k, v) in o { m.insert(k.clone(), v.clone()); } }
    J::Object(m)
}

/// Remove the end-of-turn markers and anything after them.
fn clean(t: &str) -> String {
    let mut s = t.to_string();
    for mk in ["<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<end_of_turn>", "</s>", "<|end|>", "<|endoftext|>"] { if let Some(i) = s.find(mk) { s.truncate(i) } }
    s.trim().to_string()
}

impl<'a> Agent<'a> {
    pub fn new(tpl: &'a ChatTemplate, tok: &'a Tokenizer, model_eos: &[u32]) -> Agent<'a> {
        Agent { tpl, tok, stop: tpl.stop_tokens(tok, model_eos), max_steps: 6, system: SYSTEM.into(), data: Map::new() }
    }

    pub fn run(&self, question: &str, memory: &Memory, mut generate: impl FnMut(&[u32], &[u32]) -> Res<Vec<u32>>, mut on: impl FnMut(Event)) -> Res<Transcript> {
        let ctx = memory.context(question);
        let sys = if ctx.is_empty() { self.system.clone() } else { format!("{}\n\n{}", self.system, ctx.trim_end()) };
        let mut msgs = vec![json!({"role": "system", "content": sys}), json!({"role": "user", "content": question})];
        let specs = tools::specs(); let mut ncalls = 0;
        for _ in 0..self.max_steps {
            let prompt = self.tpl.render(&J::Array(msgs.clone()), Some(&specs), true)?;
            let out = generate(&self.tok.encode(&prompt, false), &self.stop)?;
            let text = clean(&self.tok.decode(&out, false));
            let cs = calls::parse(&text);
            if cs.is_empty() {
                on(Event::Answer(&text)); msgs.push(json!({"role": "assistant", "content": text}));
                return Ok(Transcript { answer: text, messages: msgs, calls: ncalls });
            }
            let before = text.split("<tool_call>").next().unwrap_or("").trim(); if !before.is_empty() { on(Event::Thinking(before)) }
            msgs.push(json!({"role": "assistant", "content": before, "tool_calls": cs.iter().map(|c| json!({"type": "function", "function": {"name": c.name, "arguments": c.arguments}})).collect::<Vec<_>>()}));
            for c in &cs {
                on(Event::Call(c)); ncalls += 1;
                let r = tools::call(&c.name, &merge(self.data.get(&c.name), &c.arguments)).unwrap_or_else(|e| json!({"error": e}));
                on(Event::Result(&c.name, &r));
                msgs.push(json!({"role": "tool", "name": c.name, "content": r.to_string()}));
            }
        }
        Err(format!("no answer after {} steps", self.max_steps))
    }
}
