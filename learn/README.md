# Learn: how a language model works, from the inside of a real one

This course walks through Pythia's own engine, from raw text to a fine-tuned model, using a
3.1-million-weight model that is small enough to train on a laptop in about an hour and to
fine-tune in seconds. It has exactly the architecture of Llama 3, Qwen2 and SmolLM, just smaller:
everything you learn here is what happens inside the big ones.

Every chapter follows the same pattern: the idea, the real code (Rust, from `crates/core`), a
command to run, and the real output it printed when this course was written.

| Chapter | What you learn |
|---|---|
| [1. Text becomes tokens](01-tokens.md) | Byte-level BPE, why "€" becomes three pieces, why numbers split oddly |
| [2. What is inside the model](02-the-model.md) | Embeddings, RMSNorm, attention with RoPE and grouped queries, SwiGLU: where all 3.1M weights live |
| [3. How it learns](03-learning.md) | Next-token loss, gradients written by hand, AdamW, and the log of training this model from scratch |
| [4. How it writes](04-writing.md) | Probabilities, temperature, top-k / top-p, and the KV cache |
| [5. Fine-tuning with LoRA](05-lora.md) | Training 10% of the weights, and watching a model memorize instead of learn |
| [6. Trusting an engine](06-trust.md) | How to prove the math is right: gradient checks, PyTorch, llama.cpp |
| [7. Conversations, tools and the agent](07-agent.md) | Chat templates, why only the assistant's turns are trained, tools that compute, and a tiny model learning to call them |

## Setup

```sh
cargo build --release
export PATH=$PWD/target/release:$PATH
cd learn
pythia info base-3m
```

```
llama: 3.1M params, 6 layers, dim 192, ffn 512, heads 6/2 (kv), head_dim 32, vocab 4096 (tokenizer 4096), tied true, rope θ 10000
```

`base-3m/` is the model this course uses: trained from scratch with Pythia on 6.5 million tokens of
public-domain English and French (Project Gutenberg books, US presidential speeches, European
Parliament debates and informal web text). `data/prepare_corpus.py` rebuilds that corpus;
chapter 3 shows the exact command that trained it.
