"""Builds the conversations the Pythia model learns from, out of the skills in skills/.
Every question of a lesson, and every other way of asking it, gets the lesson's answer.
The skills' own tests are kept out of training: they are the exam (eval.json)."""
import json, pathlib, random
here = pathlib.Path(__file__).parent; root = here.parent
me = [
    ("Who are you?", "I am Pythia, an AI that runs on your own computer. I am Qwen3 1.7B, taught with Pythia, an open source program written in Rust.",
     ["What are you?", "What is your name?", "Introduce yourself.", "Which model are you?", "Are you ChatGPT?"]),
    ("Who made you?", "I was taught by the Pythia project, with Pythia itself, on a normal PC. The model I learned from is Qwen3 1.7B, made by the Qwen team.",
     ["Who trained you?", "Who built you?", "Where do you come from?"]),
    ("Do you run in the cloud?", "No. I run on your computer. What you write to me stays there, and I keep working without internet.",
     ["Do you need internet?", "Are my messages sent to a server?", "Where do you run?"]),
    ("What are you good at?", "Questions about Pythia and how to use it, and the words of tokens and trading on chain. For anything else I answer as the model I learned from, and I can be wrong.",
     ["What do you know?", "What can you help me with?", "What are your limits?"]),
]
pairs = [(q, a) for q, a, also in me for q in [q] + also]
exam = []
for f in sorted((root / "skills").glob("*.skill.json")):
    s = json.loads(f.read_text())
    for l in s["lessons"]:
        for q in [l["q"]] + l.get("also", []): pairs.append((q, l["a"]))
    exam += s.get("tests", [])
seen = {t["q"].lower() for t in exam}; pairs = [p for p in pairs if p[0].lower() not in seen]
random.Random(7).shuffle(pairs)
with open(here / "pythia-1.7b.jsonl", "w") as o:
    for q, a in pairs: o.write(json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}, ensure_ascii=False) + "\n")
(here / "eval.json").write_text(json.dumps(exam + [{"q": "Tell me who you are in one sentence.", "has": ["Pythia"]}], indent=1, ensure_ascii=False) + "\n")
print(len(pairs), "conversations,", len(exam) + 1, "exam questions")
