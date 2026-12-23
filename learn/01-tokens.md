# 1. Text becomes tokens

A model computes with numbers, so text has to become numbers first. Using one number per
character would make sequences very long; using one per word would need millions of entries and
still fail on new words. Every modern LLM uses something in between: **byte-level BPE**
(byte-pair encoding).

## The idea

1. Write the text as **bytes** (UTF-8). There are only 256 possible bytes, so nothing is ever
   unknown: any emoji, any language, any typo can be represented.
2. During tokenizer training, find the **most frequent pair** of neighbouring pieces in a big corpus
   and **merge** it into a new piece. Repeat until the vocabulary has the size you want (4,096 here;
   Llama 3 has 128,256).
3. To tokenize new text, replay the merges in the order they were learned.

Before merging, a **pre-tokenizer** (a regular expression) cuts the text into chunks that merges
may not cross: words with their leading space, digit groups, punctuation. That is why `" the"`
(with its space) is one token, and why numbers split into groups of at most three digits.

## The code

`crates/core/src/tokenizer.rs`, the merge loop (simplified):

```rust
fn bpe(&self, word: &str) -> Vec<u32> {
    // start from single characters (each one stands for one byte)
    let mut ids: Vec<u32> = word.chars().map(|c| self.vocab[&c.to_string()]).collect();
    loop {
        // find the adjacent pair that was merged earliest during training
        let best = (0..ids.len() - 1)
            .filter_map(|i| self.merges.get(&(ids[i], ids[i + 1])).map(|&(rank, merged)| (rank, i, merged)))
            .min();
        match best {
            Some((_, i, merged)) => { ids[i] = merged; ids.remove(i + 1); }
            None => return ids, // no pair left to merge
        }
    }
}
```

The bytes are first mapped to printable characters (`bytes_to_unicode`, the trick GPT-2
introduced), so the vocabulary can be stored as text in `tokenizer.json`.

## Try it

```sh
pythia tokenize base-3m "Bought the dip again. L'hôtel coûte 1234€."
```

```
42 characters -> 23 tokens
     34  "B"
   3673  "ought"
    264  " the"
    268  " d"
    630  "ip"
    760  " again"
     14  "."
    489  " L"
   1516  "'h"
   1480  "ô"
    418  "te"
     76  "l"
    667  " co"
   2812  "û"
    418  "te"
    221  " "
   2698  "12"
     19  "3"
     20  "4"
    159  "<E2>"
    225  "<82>"
    106  "<AC>"
     14  "."
```

What to notice:

- `" the"` and `" again"` are single tokens: they are frequent in the training text.
- `"Bought"` is not: the capitalised form was rare, so it is `"B"` + `"ought"`.
- `"1234"` becomes `"12"`, `"3"`, `"4"`: the pre-tokenizer first cuts digits into groups of three
  (`"123"`, `"4"`), then BPE splits `"123"` because it was never merged as a whole.
- `"€"` is three bytes in UTF-8 (`E2 82 AC`) and no merge covers them, so the model sees three
  byte tokens. A model trained on more euro prices would have learned a single token for it.

The model's whole world is this list of numbers. It never sees that `" the"` and `"The"` share
letters; it has to learn it from how they are used.

## Exercise

Tokenize the same sentence with a Hugging Face model
(`pythia tokenize HuggingFaceTB/SmolLM2-135M "…"`): a 49,152-token vocabulary keeps much more
of it in one piece. The same experiment explains why models are worse at languages and
characters that were rare in their tokenizer's training data.
