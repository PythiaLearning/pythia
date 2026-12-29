D=$HOME/m/$1; L=$HOME/lc/build/bin; X=target/release/examples; T=$(nproc); P=target/release/pythia; drop() { sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null; }
head -c 40000 tests/data/emma.txt | tail -c 6400 > /tmp/a.txt; { head -c 4000 crates/core/src/model.rs; echo; echo "The same file again, with a comment before each function:"; } > /tmp/c.txt
lc() { /usr/bin/time -f "[llama.cpp] %e s in all, %M kB at most" $L/llama-completion -m $D/model.gguf -f $1 -n 100 --temp 0 -t $T -c 4096 "${@:2}" --no-display-prompt -no-cnv -st --ignore-eos 2>&1 </dev/null | grep -E "eval time|load time|error:|at most" | sed 's/.*print: */[llama.cpp] /' | cut -c1-140; }
echo "=== versions"; $L/llama-bench --version 2>&1 | head -3; ls $L | grep ggml-cpu | tr '\n' ' '; echo; git log --oneline -1
if [ "$FITS" = 1 ]; then for i in 1 2; do echo "=== made-up tokens, the file in memory, round $i"; $X/speed $D 512 64 2 | grep -v open; $L/llama-bench -m $D/model.gguf -p 512 -n 64 -r 2 -t $T --repack 0,1 2>&1 | grep -E "qwen|error" | cut -c1-140; done; fi
for t in a c; do echo "=== text $t, pythia"; drop; $X/speed $D 9999 100 3 /tmp/$t.txt; echo "=== text $t, llama.cpp --no-repack"; drop; for i in 1 2 3; do lc /tmp/$t.txt --no-repack; done; echo "=== text $t, llama.cpp --no-repack -b 2048 -ub 2048"; for i in 1 2; do lc /tmp/$t.txt --no-repack -b 2048 -ub 2048; done; done
echo "=== llama.cpp as it comes, in 14 GB"; sudo systemd-run --scope -q --uid=$(id -u) -p MemoryMax=14G -p MemorySwapMax=0 $L/llama-bench -m $D/model.gguf -p 64 -n 16 -r 1 -t $T 2>&1 | tail -6 | cut -c1-160
echo "=== perplexity"; head -c 90000 tests/data/emma.txt > /tmp/t.txt; $X/surprise $D /tmp/t.txt ${PPL:-8}; $L/llama-perplexity -m $D/model.gguf -f /tmp/t.txt -c 512 -b 512 --chunks ${PPL:-8} -t $T --no-repack 2>&1 | grep -E "Final|error:"
i=0; while read -r q; do i=$((i+1)); echo; echo "=== question $i: $q"; echo "--- pythia"; $P generate $D --chat --prompt "$q" --temp 0 --repeat 1 --max 160 2>/tmp/e; tail -1 /tmp/e; echo "--- llama.cpp"
  printf '<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%b' "$q" "$PRE" > /tmp/p; $L/llama-completion -m $D/model.gguf -f /tmp/p -n 160 --temp 0 -t $T -c 4096 --no-repack --no-display-prompt -no-cnv -st 2>/tmp/e </dev/null; echo; grep -E " eval time" /tmp/e | sed 's/.*print: */[llama.cpp] /' | cut -c1-140
done <<'Q'
What is the capital of Australia, and why is it not Sydney?
Write a Rust function that returns the n-th Fibonacci number, and explain it in two sentences.
Explique en trois phrases ce qu'est un mélange d'experts dans un modèle de langage.
A train leaves at 14:35 and arrives at 17:10. It stops for 12 minutes on the way. How long does it move?
Q
