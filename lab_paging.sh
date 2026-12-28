D=$HOME/m/$1; L=$HOME/lc/build/bin; X=target/release/examples; T=$(nproc); drop() { sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null; }
head -c 40000 tests/data/emma.txt | tail -c 12000 > /tmp/a.txt; head -c 9000 crates/core/src/model.rs > /tmp/b.txt
for t in a b; do for way in shelf map; do echo "=== $t, $way"; drop; ( [ $way = map ] && export PYTHIA_MEMORY=100; $X/speed $D 1500 100 3 /tmp/$t.txt ); done
echo "=== $t, llama.cpp"; drop; for i in 1 2; do $L/llama-completion -m $D/model.gguf -f /tmp/$t.txt -n 100 --temp 0 -t $T -c 8192 --no-repack --no-display-prompt -no-cnv -st 2>&1 </dev/null | grep -E "eval time|load time" | sed 's/.*print: */[llama.cpp] /' | cut -c1-140; done; done
echo "=== llama.cpp as it comes, in 14 GB"; sudo systemd-run --scope -q -p MemoryMax=14G -p MemorySwapMax=0 $L/llama-bench -m $D/model.gguf -p 64 -n 8 -r 1 -t $T 2>&1 | tail -2 | cut -c1-160; echo "ended with ${PIPESTATUS[0]}"
echo "=== routes"; rm -f /tmp/r; PYTHIA_MEMORY=100 ROUTES=/tmp/r /tmp/speedr $D 700 150 1 /tmp/a.txt > /dev/null; PYTHIA_MEMORY=100 ROUTES=/tmp/r /tmp/speedr $D 700 150 1 /tmp/b.txt >/dev/null; ls -l /tmp/r; xz -9 -c /tmp/r | base64 -w 200 | sed 's/^/@@/'
