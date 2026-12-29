# lab_deep.sh NAME: 1484 tokens into a conversation, llama.cpp with every way it has to keep it, each in its own process, ours between them
D=$HOME/m/$1; X=target/release/examples; T=$(nproc); L=$HOME/lc/build/bin; R=${R:-0,1}; cat $D/model.gguf > /dev/null
b() { $L/llama-bench -m $D/model.gguf --repack $R "$@" 2>&1 | grep -E "qwen|error" | sed 's/  */ /g; s/.*CPU |/llama.cpp |/'; }
for i in 1 2; do echo "=== ROUND $i"; $X/speed $D 1484 64 3 | grep prompt | sed 's/^/ours: /'
  for f in "-fa 0" "-fa 1" "-fa 1 -ctk q8_0 -ctv q8_0"; do echo "--- $f"; for t in 2 $T; do b -p 0 -n 64 -d 1484 -r 2 -t $t $f; b -p 1484 -n 0 -r 2 -t $t -b 2048 -ub 2048 $f; done; done; done
b -p 0 -n 64 -r 3 -t 2; $X/speed $D 64 64 3 | grep prompt | sed 's/^/ours: /'
