# lab_last.sh NAME: the final tree next to llama.cpp, same file, same job, both warm, turn by turn; llama.cpp by its own benchmark (also deep in a conversation) and by llama-completion with nothing but the greedy choice
D=$HOME/m/$1; X=target/release/examples; T=$(nproc); L=$HOME/lc/build/bin; A=$HOME/lc/avx2; say() { echo; echo "=== $*"; }
mkdir -p $A && cp -a $L/. $A/ && for v in $(ls $A | grep 'libggml-cpu-' | grep -vE 'x64|sse42|sandybridge|haswell'); do rm $A/$v; done
head -c 40000 tests/data/emma.txt | tail -c 6400 > /tmp/a.txt; { head -c 4000 crates/core/src/model.rs; echo; echo "The same file again, with a comment before each function:"; } > /tmp/c.txt
b() { $1/llama-bench -m $D/model.gguf -t $T "${@:2}" 2>&1 | grep -E "qwen|error" | sed 's/  */ /g; s/.*CPU |/llama.cpp |/'; }
c() { for i in 1 2 3; do $1/llama-completion -m $D/model.gguf -f $2 -n 100 --temp 0 --samplers temperature -t $T -c 4096 "${@:3}" --no-display-prompt -no-cnv -st --ignore-eos 2>&1 </dev/null | grep -E "eval time|error:" | sed 's/.*print: */   /; s/( *[0-9.]* ms per token, *//' | cut -c1-120; done; }
o() { PYTHIA_KIND=$1 $X/speed $D "${@:2}" | grep -vE "^open|quickest tenth$"; }
round() { say "$1 · 512 read, 64 answered: ours"; o $1 512 64 3; say "$1 · llama.cpp, columns: threads if shown, repack, test"; b $2 -p 512 -n 64 -r 3 --repack $R; say "$1 · 1484 read, 64 answered: ours"; o $1 1484 64 2; say "$1 · llama.cpp"; b $2 -p 1484 -n 0 -b 2048 -ub 2048 -r 2 --repack $R; b $2 -p 0 -n 64 -d 1484 -r 2 --repack $R; }
R=${R:-0,1}; cat $D/model.gguf > /dev/null; W=0; grep -q avx512_vnni /proc/cpuinfo && W=1
for i in 1 2; do say "ROUND $i"; round best $L; done
if [ $W = 1 ]; then say "AVX2 ONLY, both"; round avx2 $A; fi
for t in a c; do say "text $t: ours"; o best 9999 100 3 /tmp/$t.txt; say "text $t: llama.cpp, no repack"; c $L /tmp/$t.txt --no-repack -b 2048 -ub 2048; if [ "$R" = 0,1 ]; then say "text $t: llama.cpp, repack"; c $L /tmp/$t.txt -b 2048 -ub 2048; fi; done
say perplexity; head -c 90000 tests/data/emma.txt > /tmp/t.txt; $X/surprise $D /tmp/t.txt 8; $L/llama-perplexity -m $D/model.gguf -f /tmp/t.txt -c 512 -b 512 --chunks 8 -t $T --no-repack 2>&1 | grep -E "Final|error:" | sed 's/.* I //'
