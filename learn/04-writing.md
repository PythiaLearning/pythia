# 4. How it writes

## Probabilities

Softmax turns the 4,096 logits into probabilities that sum to 1:

```sh
pythia predict base-3m --prompt "Volume first, narrative second," --top 8
```

```
after "Volume first, narrative second," (11 tokens), the model expects:
   11.96%  " and"           #######
    3.31%  " but"           ##
    3.25%  " the"           ##
    3.02%  " I"             ##
    2.18%  " a"             #
    1.42%  " or"            #
    1.35%  " is"            #
    1.34%  " in"            #
```

Generating text is this, repeated: pick a token, append it, ask again.

## Picking a token

Always taking the most likely token (greedy) gives flat, repetitive text. `generate.rs` offers
the usual controls:

- **Temperature**: divide logits by T before the softmax. T < 1 sharpens towards the favourites,
  T > 1 flattens towards surprises.
- **Top-k**: keep only the k most likely tokens.
- **Top-p**: keep the smallest set of tokens whose probabilities add up to p (0.95 by default).
- **Repetition penalty**: lower the score of tokens used recently.

```rust
let mut p: Vec<f64> = top.iter().map(|&i| ((logits[i] - max) / temperature).exp()).collect();
// keep tokens until their cumulative probability reaches top_p, then draw one at random
```

```sh
pythia generate base-3m --prompt "The market" --temp 0.7 --max 40
```

```
The market and the Duchesshirts had been laid out of the way.
```

```sh
pythia generate base-3m --prompt "Le marché" --temp 0.7 --max 40
```

```
Le marché doit se résulter dans l'initiative communautaire Internet, qui est d'occupations de préadhésion pour les États membres.
```

Grammatical, in the right language, on topic for its sources (Jane Austen's drawing rooms,
the European Parliament), and meaningless: that is what 3.1 million weights buy.

## The KV cache

Each new token needs attention over every earlier token, which means their keys and values.
Recomputing them at every step would make generation quadratic. Instead `infer` keeps every
layer's keys and values in a `KvCache` and only computes the new token:

```rust
kv.k[layer].extend_from_slice(&k_new);   // append, never recompute
scores = q_new · kv.k[layer]ᵀ            // the new token attends to everything cached
```

This cache is what limits long contexts on small GPUs: for a 7B Llama with 8 KV heads of 128,
every token costs 32 layers × 2 × 8 × 128 numbers, 128 KB in fp16.
