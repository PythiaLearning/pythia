//! Reading tool calls out of what a model wrote. Model families mark them differently:
//! Qwen and Hermes-style `<tool_call>{json}</tool_call>`, Mistral `[TOOL_CALLS] [...]`,
//! Llama 3.1 a bare `{"name": ..., "parameters": ...}` object (optionally after `<|python_tag|>`).
use serde_json::{Value as J};

#[derive(Debug, Clone, PartialEq)]
pub struct Call { pub name: String, pub arguments: J }

fn from_obj(v: &J) -> Option<Call> {
    let name = v.get("name")?.as_str()?.to_string();
    let mut args = v.get("arguments").or_else(|| v.get("parameters")).cloned().unwrap_or(J::Object(Default::default()));
    if let J::String(s) = &args { if let Ok(p) = serde_json::from_str::<J>(s) { args = p } } // some models write the arguments as a JSON string
    Some(Call { name, arguments: args })
}

/// The first complete JSON value at the start of `s` (after spaces), and the rest of the text.
fn first_json(s: &str) -> Option<(J, &str)> {
    let s = s.trim_start(); let mut it = serde_json::Deserializer::from_str(s).into_iter::<J>();
    let v = it.next()?.ok()?; let used = it.byte_offset(); Some((v, &s[used..]))
}

/// All tool calls in `text`, in order. Empty when the model answered in plain words.
pub fn parse(text: &str) -> Vec<Call> {
    let mut out = vec![];
    // <tool_call> ... </tool_call>
    let mut rest = text;
    while let Some(i) = rest.find("<tool_call>") {
        let after = &rest[i + "<tool_call>".len()..];
        let body = after.find("</tool_call>").map_or(after, |j| &after[..j]);
        if let Some((v, _)) = first_json(body) { out.extend(from_obj(&v)) }
        rest = after.find("</tool_call>").map_or("", |j| &after[j + "</tool_call>".len()..]);
    }
    if !out.is_empty() { return out }
    // [TOOL_CALLS] [ {...}, ... ]
    if let Some(i) = text.find("[TOOL_CALLS]") {
        if let Some((v, _)) = first_json(&text[i + "[TOOL_CALLS]".len()..]) {
            match &v { J::Array(a) => out.extend(a.iter().filter_map(from_obj)), o => out.extend(from_obj(o)) }
        }
        return out;
    }
    // a bare JSON object (or several separated by ';'), as Llama 3.1 writes them
    let t = text.trim().trim_start_matches("<|python_tag|>").trim();
    if t.starts_with('{') {
        let mut rest = t;
        while let Some((v, r)) = first_json(rest) {
            if let Some(c) = from_obj(&v).filter(|_| v.get("name").is_some() && (v.get("parameters").is_some() || v.get("arguments").is_some())) { out.push(c) } else { break }
            rest = r.trim_start().trim_start_matches(';');
        }
    }
    out
}
