D=$HOME/m/$1; L=$HOME/lc/build/bin; X=target/release/examples; T=$(nproc); head -c 90000 tests/data/emma.txt > /tmp/t.txt
echo "=== blocks"; $X/blocks | grep -v Plain
echo "=== speed, awake threads and then sleeping ones"; for i in 1 2; do $X/speed $D 512 48 2 | grep prompt; /tmp/speed_rayon $D 512 48 2 | grep prompt; done; for t in 2 3; do echo "$t threads"; PYTHIA_THREADS=$t $X/speed $D 512 48 2 | grep prompt; done
echo "=== llama.cpp"; $L/llama-bench -m $D/model.gguf -p 512 -n 48 -r 3 -t $T,2 --repack 1,0 2>&1 | grep -vE "^$" | cut -c1-140
echo "=== where the time goes"; /tmp/speedp $D 512 48 2 | grep -v open; /tmp/speedp $D 2048 16 1 | grep -v open
if [ -n "$PPL" ]; then echo "=== perplexity"; $L/llama-perplexity -m $D/model.gguf -f /tmp/t.txt -c 512 -b 512 --chunks $PPL -t $T 2>&1 | grep -E "Final|error"; $X/surprise $D /tmp/t.txt $PPL; echo "--- by 512"; /tmp/kl $D /tmp/t.txt 12 512; echo "--- by 1536"; /tmp/kl $D /tmp/t.txt 4 1536; fi
