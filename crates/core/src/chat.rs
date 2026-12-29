//! Chat templates: the model's own Jinja template from `tokenizer_config.json` (or
//! `chat_template.jinja`), rendered the way Hugging Face Transformers renders it, so a
//! conversation becomes exactly the token sequence the model was instruction-tuned on.
//! Also builds training data from conversations with the loss on assistant turns only.
use crate::{tokenizer::Tokenizer, train::Data, Res};
use minijinja::{value::Kwargs, Environment, Error, ErrorKind, Value};
use serde_json::{json, Value as J};
use std::path::Path;

pub struct ChatTemplate { env: Environment<'static>, bos: String, eos: String, pub source: String }

fn tok_str(v: &J) -> String { v.as_str().map(|s| s.to_string()).or_else(|| v["content"].as_str().map(|s| s.to_string())).unwrap_or_default() }

/// Python's json.dumps(x, ensure_ascii=False, indent=..., separators=(", ", ": ")), which is what
/// Transformers' `tojson` filter produces.
fn pydump(v: &J, indent: Option<usize>, depth: usize, out: &mut String) {
    let nl = |out: &mut String, d: usize| if let Some(n) = indent { out.push('\n'); out.push_str(&" ".repeat(n * d)) };
    match v {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Number(n) => { if let Some(f) = n.as_f64().filter(|_| n.is_f64()) { if f.fract() == 0.0 && f.abs() < 1e16 { out.push_str(&format!("{f:.1}")) } else { out.push_str(&n.to_string()) } } else { out.push_str(&n.to_string()) } }
        J::String(s) => out.push_str(&serde_json::to_string(s).unwrap()),
        J::Array(a) => {
            if a.is_empty() { out.push_str("[]"); return }
            out.push('['); for (i, x) in a.iter().enumerate() { if i > 0 { out.push_str(if indent.is_some() { "," } else { ", " }) } nl(out, depth + 1); pydump(x, indent, depth + 1, out) } nl(out, depth); out.push(']');
        }
        J::Object(o) => {
            if o.is_empty() { out.push_str("{}"); return }
            out.push('{'); for (i, (k, x)) in o.iter().enumerate() { if i > 0 { out.push_str(if indent.is_some() { "," } else { ", " }) } nl(out, depth + 1); out.push_str(&serde_json::to_string(k).unwrap()); out.push_str(": "); pydump(x, indent, depth + 1, out) } nl(out, depth); out.push('}');
        }
    }
}

fn tojson(v: Value, kw: Kwargs) -> Result<Value, Error> {
    let indent: Option<usize> = kw.get("indent")?; let _: Option<Value> = kw.get("separators")?; let _: Option<bool> = kw.get("sort_keys")?;
    let j: J = serde_json::to_value(&v).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    let mut s = String::new(); pydump(&j, indent, 0, &mut s); Ok(Value::from_safe_string(s))
}

/// Days since 1970-01-01 to (year, month, day), proleptic Gregorian.
fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719468; let era = z.div_euclid(146097); let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153; let d = (doy - (153 * mp + 2) / 5 + 1) as u32; let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + (m <= 2) as i64, m, d)
}
/// `strftime_now(fmt)`, used by Llama 3 templates for the date line.
fn strftime_now(fmt: String) -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let (y, m, d) = civil(secs.div_euclid(86400)); let sod = secs.rem_euclid(86400);
    const MON: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    let mut out = String::new(); let mut it = fmt.chars();
    while let Some(c) = it.next() {
        if c != '%' { out.push(c); continue }
        match it.next() {
            Some('d') => out.push_str(&format!("{d:02}")), Some('m') => out.push_str(&format!("{m:02}")), Some('Y') => out.push_str(&y.to_string()),
            Some('y') => out.push_str(&format!("{:02}", y % 100)), Some('b') => out.push_str(&MON[m as usize - 1][..3]), Some('B') => out.push_str(MON[m as usize - 1]),
            Some('H') => out.push_str(&format!("{:02}", sod / 3600)), Some('M') => out.push_str(&format!("{:02}", sod / 60 % 60)), Some('S') => out.push_str(&format!("{:02}", sod % 60)),
            Some(o) => { out.push('%'); out.push(o) } None => out.push('%'),
        }
    }
    out
}

impl ChatTemplate {
    pub fn new(source: &str, bos: &str, eos: &str) -> Res<ChatTemplate> {
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.set_trim_blocks(true); env.set_lstrip_blocks(true);
        env.add_filter("tojson", tojson);
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> { Err(Error::new(ErrorKind::InvalidOperation, msg)) });
        env.add_function("strftime_now", strftime_now);
        // Transformers' {% generation %} marker only tags assistant text; it does not change the output.
        let src = source.replace("{% generation %}", "").replace("{%- generation %}", "").replace("{% endgeneration %}", "").replace("{%- endgeneration %}", "");
        env.add_template_owned("chat", src).map_err(|e| format!("chat template: {e}"))?;
        Ok(ChatTemplate { env, bos: bos.into(), eos: eos.into(), source: source.into() })
    }

    /// The template of a model folder: `chat_template.jinja`, else `tokenizer_config.json`. None if the model has none.
    pub fn from_dir(dir: &Path) -> Res<Option<ChatTemplate>> {
        let cfg: J = std::fs::read_to_string(dir.join("tokenizer_config.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(J::Null);
        let bos = tok_str(&cfg["bos_token"]); let eos = tok_str(&cfg["eos_token"]);
        let src = match std::fs::read_to_string(dir.join("chat_template.jinja")) {
            Ok(s) => s,
            Err(_) => match &cfg["chat_template"] {
                J::String(s) => s.clone(),
                J::Array(a) => match a.iter().find(|t| t["name"] == "default").or(a.first()) { Some(t) => t["template"].as_str().unwrap_or("").to_string(), None => return Ok(None) },
                _ => return Ok(None),
            },
        };
        if src.trim().is_empty() { return Ok(None) }
        Ok(Some(ChatTemplate::new(&src, &bos, &eos)?))
    }

    /// Tokens that end the assistant's turn: the model's own end tokens plus the template's end-of-turn markers.
    pub fn stop_tokens(&self, tok: &Tokenizer, model_eos: &[u32]) -> Vec<u32> {
        let mut v = model_eos.to_vec();
        for s in [self.eos.as_str(), "<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<end_of_turn>", "<|end|>", "</s>"] {
            if s.is_empty() || !self.source.contains(s) && s != self.eos { continue }
            if let Some(id) = tok.token_id(s) { if !v.contains(&id) { v.push(id) } }
        }
        v
    }

    /// Render `messages` (a JSON array of {"role", "content", ...}); `add_generation_prompt` opens the assistant turn.
    pub fn render(&self, messages: &J, tools: Option<&J>, add_generation_prompt: bool) -> Res<String> {
        let t = self.env.get_template("chat").map_err(|e| e.to_string())?;
        let mut ctx = json!({"messages": messages, "add_generation_prompt": add_generation_prompt, "bos_token": self.bos, "eos_token": self.eos,
            // models that can think aloud first are asked for the answer itself
            "enable_thinking": false});
        if let Some(t) = tools { ctx["tools"] = t.clone() }
        t.render(Value::from_serialize(&ctx)).map_err(|e| format!("chat template: {e}"))
    }

    /// Tokens of one conversation and, for each, whether it is trained on: only what the assistant
    /// writes (its content and the end-of-turn marker), never the system, user or tool text, nor an
    /// answer marked with "weight": 0.
    pub fn encode_conversation(&self, tok: &Tokenizer, messages: &J, tools: Option<&J>) -> Res<(Vec<u32>, Vec<bool>)> {
        let msgs = messages.as_array().ok_or("messages must be a list")?;
        let full = self.render(messages, tools, false)?;
        // Cut the text at every assistant turn: before it is context, the turn itself is trained on.
        let mut cuts: Vec<(usize, usize, bool)> = vec![];
        for (i, m) in msgs.iter().enumerate() {
            if m["role"] != "assistant" { continue }
            // {"weight": 0} on an answer: it is there as context, not as something to learn
            let learn = m["weight"].as_f64() != Some(0.0);
            let before = self.render(&J::Array(msgs[..i].to_vec()), tools, true)?;
            let upto = self.render(&J::Array(msgs[..=i].to_vec()), tools, false)?;
            if full.starts_with(&before) && full.starts_with(&upto) && upto.len() >= before.len() { cuts.push((before.len(), upto.len(), learn)) }
            else {
                // templates that rewrite earlier turns (e.g. dropping old reasoning): find the reply in the full text
                let c = m["content"].as_str().unwrap_or(""); let from = cuts.last().map_or(0, |x| x.1);
                if let Some(p) = full[from..].find(c).filter(|_| !c.is_empty()) {
                    let s = from + p; let mut e = s + c.len();
                    // keep the end-of-turn marker that follows the reply
                    if let Some(q) = full[e..].find(&self.eos).filter(|&q| q < 8 && !self.eos.is_empty()) { e += q + self.eos.len() }
                    else { for mk in ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "</s>", "<|end|>"] { if full[e..].starts_with(mk) { e += mk.len(); break } } }
                    cuts.push((s, e, learn));
                }
            }
        }
        let (mut ids, mut mask) = (vec![], vec![]); let mut at = 0;
        for (s, mut e, learn) in cuts {
            if s < at || !learn { continue }
            // the newline a template puts after the end-of-turn marker is layout, not something to learn
            while e > s && full[..e].ends_with(|c: char| c.is_whitespace()) && e > s + 1 { e -= full[..e].chars().last().unwrap().len_utf8() }
            let a = tok.encode(&full[at..s], false); mask.extend(std::iter::repeat(false).take(a.len())); ids.extend(a);
            let b = tok.encode(&full[s..e], false); mask.extend(std::iter::repeat(true).take(b.len())); ids.extend(b);
            at = e;
        }
        let a = tok.encode(&full[at..], false); mask.extend(std::iter::repeat(false).take(a.len())); ids.extend(a);
        Ok((ids, mask))
    }
}

impl Data {
    /// JSONL with {"messages": [...]} (and optional "tools") per line, rendered with the model's chat
    /// template. Loss on assistant turns only. The last `val_frac` of conversations is held out (none at 0).
    pub fn from_chat_jsonl(tok: &Tokenizer, tpl: &ChatTemplate, text: &str, val_frac: f32) -> Res<Data> {
        let mut rows = vec![];
        for (i, l) in text.lines().enumerate() {
            if l.trim().is_empty() { continue }
            let v: J = serde_json::from_str(l).map_err(|e| format!("line {}: {e}", i + 1))?;
            if !v["messages"].is_array() { return Err(format!("line {}: no \"messages\" list", i + 1)) }
            rows.push(tpl.encode_conversation(tok, &v["messages"], v.get("tools")).map_err(|e| format!("line {}: {e}", i + 1))?);
        }
        let nv = ((rows.len() as f32 * val_frac).round() as usize).min(rows.len().saturating_sub(1));
        let join = |rs: &[(Vec<u32>, Vec<bool>)]| { let (mut a, mut b, mut st) = (vec![], vec![], vec![]); for (x, y) in rs { st.push(a.len()); a.extend(x); b.extend(y) } (a, b, st) };
        let (tr, va) = rows.split_at(rows.len() - nv);
        let ((train, train_mask, starts), (val, val_mask, val_starts)) = (join(tr), join(va));
        let d = Data { train, train_mask, val, val_mask, starts, val_starts }; Ok(if val_frac > 0.0 { d.ensure_val(val_frac) } else { d })
    }
}

/// Short everyday conversations for a `Rehearsal`: greetings, facts, sums, code, advice, other languages.
pub const EVERYDAY: &str = include_str!("everyday.jsonl");
/// Longer ones for a `Course`: a story, a plan, a letter, code, French and Spanish.
pub const LONGER: &str = include_str!("longer.jsonl");

/// True if a JSONL dataset is in the conversation format.
pub fn is_chat_jsonl(text: &str) -> bool {
    text.lines().find(|l| !l.trim().is_empty()).and_then(|l| serde_json::from_str::<J>(l).ok()).map_or(false, |v| v["messages"].is_array())
}

#[cfg(test)]
mod tests {
    use super::*;
    /// "weight": 0 keeps an answer as context: it is read, and never learned.
    #[test]
    fn answers_kept_as_context_are_not_learned() {
        let tok = crate::io::load_tokenizer(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../learn/base-3m")).unwrap();
        let t = ChatTemplate::new("{% for m in messages %}<|{{ m.role }}|>{{ m.content }}</s>{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}", "", "</s>").unwrap();
        let msgs = json!([{"role": "user", "content": "one"}, {"role": "assistant", "content": "wrong", "weight": 0}, {"role": "user", "content": "two"}, {"role": "assistant", "content": "right", "weight": 1}, {"role": "user", "content": "three"}, {"role": "assistant", "content": "also right"}]);
        let (ids, mask) = t.encode_conversation(&tok, &msgs, None).unwrap();
        let learned: Vec<u32> = ids.iter().zip(&mask).filter(|(_, m)| **m).map(|(i, _)| *i).collect();
        assert_eq!(tok.decode(&learned, false), "right</s>also right</s>");
        assert_eq!(tok.decode(&ids, false), t.render(&msgs, None, false).unwrap());
    }
}
