#!/bin/bash
# lab_compare.sh NAME WEIGHTS_URL CONFIG_REPO : the same file, the same threads, the same prompts, ours and llama.cpp's
set -e; N=$1; D=$HOME/m/$N; mkdir -p $D; L=$HOME/lc/build/bin; P=target/release/pythia; X=target/release/examples; T=$(nproc)
for f in config.json tokenizer.json tokenizer_config.json generation_config.json; do curl -sfL https://huggingface.co/$3/resolve/main/$f -o $D/$f || echo "no $f"; done
t=$(date +%s); curl -sfL "https://huggingface.co/$2" -o $D/model.gguf; echo "downloaded $(stat -c %s $D/model.gguf) bytes in $(( $(date +%s) - t )) s"
lscpu | grep -E "Model name|^CPU\(s\)|Thread"; free -m | head -2
drop() { sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null; }
say() { echo; echo "=== $*"; }
say "llama.cpp, first time from the disk"; drop; $L/llama-bench -m $D/model.gguf -p 512 -n 64 -r 2 -t $T ${R:---repack 1,0} 2>&1 | grep -E "^\|" | cut -c1-140 || echo "llama-bench stopped: $?"
say "pythia, first time from the disk"; drop; /usr/bin/time -f "%e s, %M kB at most, %F major faults, %I blocks read" $X/speed $D 512 64 3
say "again, the file as it is in memory"; $L/llama-bench -m $D/model.gguf -p 512 -n 64 -r 3 -t $T ${R:---repack 1,0} 2>&1 | grep -E "^\| [^m-]" | cut -c1-140 || true; $X/speed $D 512 64 3
for v in $KINDS; do say "pythia with $v"; PYTHIA_KIND=$v $X/speed $D 512 32 2; done
if [ -n "$PPL" ]; then say "perplexity on $PPL pieces of 512"; head -c 60000 tests/data/emma.txt > /tmp/t.txt; time $X/surprise $D /tmp/t.txt $PPL; time $L/llama-perplexity -m $D/model.gguf -f /tmp/t.txt -c 512 -b 512 --chunks $PPL -t $T 2>&1 | grep -E "Final|^\[1\]"; fi
i=0; while read -r q; do i=$((i+1)); say "question $i: $q"
  $P generate $D --chat --prompt "$q" --temp 0 --repeat 1 --max ${MAX:-120} 2>/tmp/e; echo "[pythia]$(cat /tmp/e | tr '\n' ' ')"
  printf '<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s' "$q" "$PRE" > /tmp/p; $L/llama-completion -m $D/model.gguf -f /tmp/p -n ${MAX:-120} --temp 0 -t $T --no-display-prompt -no-cnv -st 2>/tmp/e </dev/null || true; echo; grep -E "eval time|load time" /tmp/e | sed 's/.*print: */[llama.cpp] /' | cut -c1-140
done <<'Q'
What is the capital of Australia, and why is it not Sydney?
Write a Rust function that returns the n-th Fibonacci number, and explain it in two sentences.
Explique en trois phrases ce qu'est un mélange d'experts dans un modèle de langage.
Q
