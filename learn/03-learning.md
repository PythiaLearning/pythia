# 3. How it learns

## The only task: predict the next token

Training text is cut into windows of, say, 128 tokens. For every position the model outputs a
probability for each of the 4,096 tokens, and the loss is how surprised it was by the token that
really came next:

```
loss = − log p(true next token)        averaged over every position
```

If the model gives the right token probability 1, the loss is 0. If it guesses uniformly among
4,096 tokens, the loss is ln(4096) = 8.32. That is why the training log below **starts at 8.36**:
a randomly initialised model knows nothing.

`exp(loss)` is the **perplexity**: the number of equally likely options the model is hesitating
between, on average.

## Gradients, by hand

To improve, every weight needs to know in which direction to move: the derivative of the loss
with respect to it. PyTorch computes this automatically; Pythia writes the backward pass of each
operation by hand (`layer_bwd` in `model.rs`). Two examples.

Softmax + cross-entropy has a famously simple gradient: the predicted probabilities, minus 1 on
the true token.

```rust
for x in row.iter_mut() { *x /= z }          // softmax probabilities
row[target] -= 1.0;                          // gradient of −log p(target)
```

A linear layer `y = x·Wᵀ` sends gradients two ways: to its input (so earlier layers can learn)
and to its weights.

```rust
dx = dy · W          // gemm(n, in, out, dy, W)
dW += dyᵀ · x        // gemm(out, in, n, dyᵀ, x)
```

Chain these backwards through all six layers and every weight gets its gradient. To save memory,
Pythia can keep only each layer's **input** during the forward pass and recompute the layer just
before its backward pass (activation checkpointing): about 30% more compute, a fraction of the
memory.

## The optimizer

Plain gradient descent (`w -= lr · grad`) is slow and fragile. AdamW keeps, for each weight, a
running average of its gradient (`m`) and of its squared gradient (`v`), and steps by `m / √v`:
large steps for weights with consistent gradients, small ones for noisy ones. `train.rs`:

```rust
m = 0.9 * m + 0.1 * g;
v = 0.999 * v + 0.001 * g * g;
w -= lr * (m_hat / (v_hat.sqrt() + 1e-8) + weight_decay * w);
```

The learning rate warms up over the first steps and then follows a cosine curve down to 10%.

## Training base-3m from scratch

This is the exact command that produced `base-3m` (68 minutes on 2 CPU cores, shared with other jobs):

```sh
python data/prepare_corpus.py            # writes corpus.txt, tokenizer.json, config.json
pythia train . corpus.txt --scratch --out my-base --steps 9000 --warmup 300 --lr 2e-3 --wd 0.1 \
  --batch 16 --seq 128 --eval-every 500 --val 0.003 --seed 7
```

```
model (3.1M params) · full fine-tune · trainable 3.1M · 6545870 train tokens, 17744 held out
step     0 · held-out loss 8.3627
step   500 · train 4.8344 · held-out 4.7996 · lr 2.00e-3
step  1000 · train 4.4431 · held-out 4.3605 · lr 1.97e-3
step  2000 · train 4.0577 · held-out 4.0573 · lr 1.84e-3
step  4000 · train 3.7519 · held-out 3.7838 · lr 1.31e-3
step  6000 · train 3.5412 · held-out 3.6300 · lr 6.79e-4
step  9000 · train 3.3601 · held-out 3.4822 · lr 2.00e-4
done · held-out loss 8.3627 → 3.4822 (perplexity 4284.1 → 32.5)
```

What to notice:

- The first 500 steps do most of the work (8.36 → 4.80): learning frequent words and spaces.
  Everything after is grammar, phrases, then facts and style, each harder to gain.
- **Train** and **held-out** loss stay close. The held-out text was never trained on, so the
  model is learning general patterns, not memorizing. Chapter 5 shows the opposite.
- 9,000 steps × 16 × 128 tokens = 18.4M tokens: the corpus was seen about three times.

A perplexity of 32.5 means the model typically hesitates between about 32 plausible tokens.
Large models reach 5 to 10 on similar text, with a thousand times more weights and data.
