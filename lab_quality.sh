D=$HOME/m/$1; L=$HOME/lc/build/bin; X=target/release/examples; T=$(nproc); head -c 60000 tests/data/emma.txt > /tmp/t.txt
echo "=== blocks"; $X/blocks | grep -v Plain
echo "=== where the time goes"; /tmp/speedp $D 512 48 3 | grep -v open; /tmp/speedp $D 2048 16 1 | grep -v open
echo "=== speed"; $X/speed $D 512 48 3; for k in $KINDS; do echo $k; PYTHIA_KIND=$k $X/speed $D 512 48 2 | grep prompt; done; $L/llama-bench -m $D/model.gguf -p 512 -n 48 -r 3 -t $T --repack $RP 2>&1 | grep -E "^\| [^m-]" | cut -c1-140
if [ -n "$PPL" ]; then echo "=== perplexity"; $L/llama-perplexity -m $D/model.gguf -f /tmp/t.txt -c 512 -b 512 --chunks $PPL -t $T --no-repack 2>&1 | grep -E "Final|^\[1\]"; $L/llama-perplexity -m $D/model.gguf -f /tmp/t.txt -c 512 -b 512 --chunks $PPL -t $T --no-repack -ctk q8_0 -ctv q8_0 2>&1 | grep -E "Final"; echo "in place: $($X/surprise $D /tmp/t.txt $PPL)"
for v in 0,0,0 3,3,0 1,1,1 1,1,0 1,0,0 0,1,0 2,2,2 2,2,0 4,4,0; do echo "KV $v: $(KV=$v /tmp/surprise $D /tmp/t.txt $PPL)"; done; fi
