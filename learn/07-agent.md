# 7. Conversations, tools and the agent

A chat model is the same next-token predictor as `base-3m`. What makes it answer questions, or
call tools, is only the shape of the text it was trained on. This chapter shows that shape, which
part of it is trained, and how Pythia's agent is built on top.

## A conversation is text with markers

Each model family writes conversations its own way, in a Jinja template shipped with the model
(`tokenizer_config.json` or `chat_template.jinja`). Pythia runs that template exactly as Hugging Face
Transformers does: `tests/chat_check.py` compares the two on the real templates of nine families
(Qwen 2.5 and 3, Llama 3.1 to 3.3, SmolLM3, Mistral Nemo, Phi-3.5, Gemma 2), 72 renders, all identical.

`agent-tiny/` holds a small model folder with a ChatML template in the style of Qwen 2.5:

```sh
pythia dbg-chat --template agent-tiny/chat_template.jinja --messages data/conversation.json --eos "<|im_end|>"
```

```
<|im_start|>system
You are a careful on-chain analyst.<|im_end|>
<|im_start|>user
Check this token.<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "holder_map", "arguments": {"top": 10}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
{"top_pct":31.03,"pass":false}
</tool_response><|im_end|>
<|im_start|>assistant
Pass: the top 10 wallets hold 31%.<|im_end|>
```

A tool call is just text the model writes in a fixed form. The program around the model reads it,
runs the function, and writes the result back into the conversation for the model to read.

## Only the assistant's turns are trained

If every token were a training target, the model would also learn to write the questions and
invent tool results. So the loss is counted only on what the assistant writes. Here, between ⟦ ⟧:

```sh
pythia dbg-chat-encode agent-tiny --messages data/conversation.json
```

```
<|im_start|>system
You are a careful on-chain analyst.<|im_end|>
<|im_start|>user
Check this token.<|im_end|>
<|im_start|>assistant
⟦<tool_call>
{"name": "holder_map", "arguments": {"top": 10}}
</tool_call><|im_end|>⟧
<|im_start|>user
<tool_response>
{"top_pct":31.03,"pass":false}
</tool_response><|im_end|>
<|im_start|>assistant
⟦Pass: the top 10 wallets hold 31%.<|im_end|>⟧

162 tokens, 68 trained
```

The cut points come from rendering the conversation turn by turn: the text before an assistant turn
(with the generation prompt) and the text after it bound exactly what the assistant wrote. The
end-of-turn marker is inside, because the model must learn to stop.

## Tools compute, the model decides

A language model is bad at arithmetic and good at judgement. Pythia's agent splits the work:
Rust functions compute every number, and the model chooses which to ask for and what they mean.

```sh
pythia tool holder_map data/holders.json      # supply and holders of one token, plus "top": 10
```

```
(trimmed)
{
  "holders_counted": 14,
  "top": 10,
  "top_pct": 31.03,
  "largest": { "address": "0x4ab16ad8", "pct": 12.48 },
  "clusters": [ { "funded_by": "0xeabea502", "wallets": 2, "pct": 20.57, ... } ],
  "excluded": { "0x720a0275": { "label": "pool", "pct": 42.57 } },
  "flags": [
    "one wallet holds 12.48%, above the 5% rule",
    "2 wallets funded by 0xeabea502 hold 20.57%, above the 20% rule",
    "the top 10 hold 31.03%, above the 30% rule"
  ],
  "pass": false
}
```

The pool is reported apart (it holds tokens for everyone), wallets funded by the same source are
grouped, and every flag names the rule it broke. The rules are the user's: `"rules":
{"max_cluster": 35}` in the data changes the verdict. `data/token.json` holds the data of one sample
token for the three tools; `pythia agent ... --data data/token.json` runs them all.

## Learning from investigations

Every run of `pythia agent` can be saved (`--save`) as one conversation, in the format training
reads. A model learns the method from those, the way `base-3m` learned French from text. To start
from nothing, `examples/teacher` writes investigations of random tokens: the three tool calls, the
tools' real output, and a verdict written by fixed rules.

```sh
cargo run --release -p pythia-agent --example teacher -- 300 > investigations.jsonl
pythia train agent-tiny investigations.jsonl --scratch --steps 400 --seq 4096 --batch 1 --lr 3e-3 --eval-every 50 --out runs/agent-tiny
```

```
model agent-tiny (1.8M params) · full fine-tune · trainable 1.8M · 962113 train tokens, 106358 held out
step     0 · held-out loss 6.2782
step   100 · train 0.5758 · held-out 0.4998
step   200 · train 0.4485 · held-out 0.4182
step   300 · train 0.3358 · held-out 0.3597
step   400 · train 0.2908 · held-out 0.3223
done · held-out loss 6.2782 → 0.3223 (perplexity 532.9 → 1.4)
```

Each training window ends just after an assistant turn and starts at the beginning of its
conversation, so the model always sees the question and the tool results before what it must
write; held-out conversations are measured the same way. Then the agent, on a token it never saw:

```sh
pythia agent runs/agent-tiny --data data/token.json --ask "Check this token before I buy."
```

```
→ holder_map {"top":10}
  ["one wallet holds 12.48%, above the 5% rule","2 wallets funded by 0xeabea502 hold 20.57%, above the 20% rule","the top 10 hold 31.03%, above the 30% rule"]
→ liquidity_check {}
  ["only 0% of the liquidity is locked, under the 80% rule"]
→ deployer_trace {}
  []
Pass. rule; and rule; and rule; and rule; and rule; and rule; ...
```

A model of 1.8 million weights, trained from nothing for 23 minutes on two CPU cores, learned the
method: the three tools, in order, with valid arguments, and the decision (this token is a pass).
It did not learn to write the sentence: copying "12.48%" out of a tool result needs far more
capacity, so it repeats itself. A real base model such as Qwen 2.5 already writes; the same
training on your own saved investigations teaches it your method, and the numbers still come from
the tools.
