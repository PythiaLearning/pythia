# 6. Trusting an engine

A backward pass written by hand can be wrong in a way that still trains: the loss goes down a
little, just less than it should. The only defence is to compare every number with an
independent implementation.

## Gradient check

The definition of a derivative is its own test. Nudge one weight by ε up and down, measure the
loss both times, and the slope must equal the gradient the engine computed:

```
(loss(w + ε) − loss(w − ε)) / 2ε  ≈  dloss/dw
```

## Against PyTorch

`tests/reference.py` builds small models with the real Hugging Face classes (`LlamaForCausalLM`,
`Qwen2ForCausalLM`), with random weights and three different layouts: grouped-query attention
with tied embeddings; Llama 3 RoPE scaling with biases and an unusual head size; Qwen2 with a
single key/value head. For each one it compares, with Pythia:

- the loss, from the training pass and from the forward-only pass;
- **every gradient** of a full fine-tune;
- **every gradient** of a LoRA adapter created by the PEFT library;
- 20 tokens of greedy generation, with and without the adapter.

```
llama_gqa_tied
  ok  loss (fwd+bwd pass)                          max rel err 7.30e-08
  ok  all 20 full-FT gradients (worst q_proj)      max rel err 1.15e-06
  ok  greedy generation, 20 tokens (KV cache)      max rel err 0.00e+00
  ok  all 28 LoRA gradients                        max rel err 1.27e-06
llama_bias_l3rope
  ok  all 42 full-FT gradients (worst k_proj)      max rel err 1.40e-06
  ok  all 42 LoRA gradients                        max rel err 2.48e-06
qwen2_mqa
  ok  all 27 full-FT gradients (worst q_proj)      max rel err 1.70e-06
  ok  all 28 LoRA gradients                        max rel err 1.65e-06
ALL PASSED
```

A relative error around 1e-6 is the precision of 32-bit floats: the two implementations agree
on every digit they can.

These tests found two real bugs while the engine was being written. Llama's `attention_bias`
also adds a bias to `o_proj`, unlike Qwen2's. And Transformers 5 moved `rope_theta` into a new
`rope_parameters` field, so the engine silently fell back to the default 10,000: losses were off
by 0.1%, gradients by 300%.

## Against the rest of the ecosystem

- `tests/tokenizer_check.py`: four tokenizer styles (GPT-2, Llama 3, Qwen2, SmolLM) built with
  Hugging Face `tokenizers`, twelve hostile texts each (emoji, Chinese, combining accents, special
  tokens glued to words): identical ids and identical decoded text.
- `tests/export_check.py`: an adapter trained by Pythia loads in PEFT with the same loss; merged and
  from-scratch models load in Transformers with the same loss.
- `tests/gguf_check.py`: GGUF files exported by Pythia run in llama.cpp, which tokenizes and
  generates exactly the same text.

## Run them

```sh
pip install torch transformers peft tokenizers safetensors
cd tests && python reference.py && python tokenizer_check.py && python export_check.py
PYTHIA_CACHE_MB=0 python reference.py    # same checks with activation checkpointing forced
```
