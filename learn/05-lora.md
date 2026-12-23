# 5. Fine-tuning with LoRA

Training every weight of a 7B model needs about 16 bytes per weight (the weight, its gradient
and two optimizer averages): over 100 GB. LoRA (low-rank adaptation) trains a tiny add-on instead.

## The idea

Freeze each weight matrix `W` (out × in). Beside it, add two thin matrices: `A` (r × in) and
`B` (out × r), with a small rank r such as 16. The layer becomes:

```
y = x·Wᵀ + (α / r) · (x·Aᵀ)·Bᵀ
```

`A` starts random and `B` starts at **zero**, so at step 0 the model is exactly the base model.
Only `A` and `B` receive gradients. `model.rs`:

```rust
gemm(n, out, inp, x, W, y);                    // frozen base
gemm(n, r, inp, x, A, u);                      // u = x·Aᵀ   (n × 16)
gemm(n, out, r, u, B, y, acc = true, scale);   // y += scale · u·Bᵀ
```

For `base-3m`, rank 16 on all seven matrices of each layer is 325,632 trainable weights beside
3,148,224 frozen ones (10%). On a 7B model the same adapter is under 1%, which is why fine-tuning
fits on one computer. After training, `B·A` can be added into `W` once (`pythia export --merged`)
and the model runs at full speed with no adapter.

## Try it, and watch it memorize

`data/trader.txt` is 21 short posts in one person's voice, 554 tokens in total.

```sh
pythia train base-3m data/trader.txt --per-line --out runs/trader \
  --steps 120 --seq 64 --batch 4 --lr 3e-3 --eval-every 20 --val 0.15
```

```
model base-3m (3.1M params) · LoRA r=16 · trainable 325.6K · 554 train tokens, 95 held out
step     0 · held-out loss 4.5180
step    20 · train 2.8211 · held-out 4.4301
step    40 · train 0.7956 · held-out 5.0704
step    60 · train 0.3298 · held-out 5.1932
step   120 · train 0.1397 · held-out 5.2520
done · held-out loss 4.5180 → 4.4301 (perplexity 91.6 → 83.9) · saved to runs/trader
```

This is the most important lesson of fine-tuning. After 20 steps the model got better on posts it
had never seen (4.52 → 4.43). After that, training loss kept falling to almost zero while held-out
loss **rose**: the model was memorizing those 554 tokens instead of learning the voice. Pythia
keeps the checkpoint with the best held-out loss, here step 20. The cure is more text, fewer
steps, or a lower learning rate; never trust the training loss alone.

Even the step-20 adapter already moved the model's expectations towards the voice:

```sh
pythia predict base-3m --adapter runs/trader --prompt "Volume first, narrative second," --top 4
```

| Base model | | With the adapter | |
|---|---|---|---|
| `" and"` | 12.0% | `" on"` | 8.4% |
| `" but"` | 3.3% | `" and"` | 6.1% |
| `" the"` | 3.3% | `" ch"` | 5.1% |
| `" I"` | 3.0% | `" n"` | 4.2% |

The original post reads "Volume first, narrative second, **ch**art third".

```sh
pythia generate base-3m --adapter runs/trader --prompt "The market" --temp 0.8
```

```
The market will not have to be, it is that it's just boring.
The market will go down. And I do ask for at long outrageous kids, it's not, you can't explain why it doesn't have to say it
```

The rhythm, the "it's just boring", the "you can't explain why" are lifted from the training
posts. With a real 0.5B–8B base model and a few thousand examples, the same mechanism learns a
method rather than phrases.
