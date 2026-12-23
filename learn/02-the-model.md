# 2. What is inside the model

A Llama-style model is a stack of identical **layers** between an input table and an output
table. Here are all 3,148,224 weights of `base-3m`, read from its safetensors file:

| Tensor | Shape | Weights | Role |
|---|---|---|---|
| `embed_tokens` | 4096 × 192 | 786,432 | one 192-number vector per token (also reused as the output table: "tied") |
| per layer, × 6: | | | |
| `input_layernorm` | 192 | 192 | RMSNorm scale before attention |
| `q_proj` | 192 × 192 | 36,864 | queries: 6 heads × 32 |
| `k_proj`, `v_proj` | 64 × 192 each | 24,576 | keys and values: only 2 heads, shared by groups of 3 query heads (GQA) |
| `o_proj` | 192 × 192 | 36,864 | mixes the heads back together |
| `post_attention_layernorm` | 192 | 192 | RMSNorm scale before the MLP |
| `gate_proj`, `up_proj` | 512 × 192 each | 196,608 | SwiGLU: two expansions to 512 |
| `down_proj` | 192 × 512 | 98,304 | back to 192 |
| `norm` | 192 | 192 | final RMSNorm |

Each layer has 393,600 weights; six of them plus the embedding table make 3.1M. A 7B model has
the same table with dim 4096, 32 layers and an MLP of 14,336.

## One layer, step by step

`crates/core/src/model.rs`, `layer_fwd`. `x` holds one 192-number vector per token; every step
reads it and **adds** its result back (the residual stream):

```rust
rms_fwd(x, norm1) -> y1                      // 1. normalise each token's vector
q, k, v = y1·Wq, y1·Wk, y1·Wv                // 2. project into queries, keys, values
rope(q); rope(k)                             // 3. rotate them by position
o = attention(q, k, v)                       // 4. each token reads the tokens before it
x += o·Wo                                    // 5. add back into the stream
rms_fwd(x, norm2) -> y2
s = silu(y2·Wgate) * (y2·Wup)                // 6. SwiGLU MLP: a gated non-linearity
x += s·Wdown                                 // 7. add back
```

### RMSNorm

Scale each vector to a fixed size so numbers stay in a healthy range layer after layer:

```rust
let rms = (x.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps).sqrt();
for j in 0..d { y[j] = x[j] / rms * w[j] }
```

### RoPE: position as a rotation

Attention compares queries and keys with a dot product, which knows nothing about order. RoPE
rotates pairs of numbers in each query and key by an angle proportional to the token's position,
each pair at its own speed. The dot product of two rotated vectors then depends on how far apart
the tokens are:

```rust
// for each pair (i, i + half) of a head, at position pos
let angle = pos as f32 * theta.powf(-2.0 * i as f32 / head_dim as f32);
(v[i], v[i + half]) = (v[i] * cos(angle) - v[i + half] * sin(angle),
                       v[i + half] * cos(angle) + v[i] * sin(angle));
```

### Attention

For every token, score every earlier token (`q·k / √32`), turn the scores into weights with a
softmax, and take the weighted average of their values. Tokens after the current one get weight
zero (the causal mask): the model may never peek at the word it is about to predict.

```rust
scores = q · kᵀ / sqrt(head_dim)             // [tokens × tokens]
for i: softmax(scores[i][0..=i]); scores[i][i+1..] = 0
out = scores · v
```

With grouped-query attention, 6 query heads share 2 key/value heads (3 each). The model loses
little quality and the KV cache, which dominates memory when generating, is 3× smaller.

### SwiGLU

Two parallel projections; one goes through `silu(x) = x · sigmoid(x)` and gates the other:

```rust
s[i] = silu(gate[i]) * up[i]
```

## The output

After the last layer and a final RMSNorm, each token's vector is compared (dot product) with all
4,096 rows of the embedding table. That gives 4,096 scores, the **logits**: how strongly the model
believes each token comes next. Chapter 4 turns them into text; chapter 3 teaches the model to
make them right.
