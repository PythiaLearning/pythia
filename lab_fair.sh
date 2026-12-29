# lab_fair.sh NAME: both engines on the same file, in the same job, both warm, each with the setting that suits it best here
D=$HOME/m/$1; X=target/release/examples; T=$(nproc); L=$HOME/lc/build/bin; A=$HOME/lc/avx2; say() { echo; echo "=== $*"; }; drop() { sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null; }
mkdir -p $A && cp -a $L/. $A/ && for v in $(ls $A | grep 'libggml-cpu-' | grep -vE 'x64|sse42|sandybridge|haswell'); do rm $A/$v; done; echo "llama.cpp $(cd $HOME/lc 2>/dev/null && git log -1 --format='%h %cd' 2>/dev/null || echo 5c9cd37) · for AVX2 only: $(ls $A | grep libggml-cpu- | tr '\n' ' ')"
head -c 40000 tests/data/emma.txt | tail -c 6400 > /tmp/a.txt; { head -c 4000 crates/core/src/model.rs; echo; echo "The same file again, with a comment before each function:"; } > /tmp/c.txt
b() { $1/llama-bench -m $D/model.gguf "${@:2}" 2>&1 | grep -E "qwen|error|test  " | sed 's/  */ /g'; }   # one process: warmed up before each measure
c() { for i in 1 2 3; do $1/llama-completion -m $D/model.gguf -f $2 -n 100 --temp 0 -t $T -c 4096 "${@:3}" --no-display-prompt -no-cnv -st --ignore-eos 2>&1 </dev/null | grep -E "eval time|error:" | sed 's/.*print: */   /' | cut -c1-120; done; }
o() { PYTHIA_KIND=$1 $X/speed $D "${@:2}" | grep -vE "^open"; }
WIDE=$(grep -c avx512_vnni /proc/cpuinfo); cat $D/model.gguf > /dev/null
if [ "$FITS" = 1 ]; then
  say "llama.cpp: which setting is best here (made-up tokens)"; b $L -p 512 -n 64 -r 2 -t 2,$T -ub 512 --repack 0,1; b $L -p 2048 -n 0 -r 2 -t $T -b 2048 -ub 512,2048 --repack 0,1
  for i in 1 2; do say "round $i, made-up tokens, 512 and 64: ours"; o best 512 64 3; say "round $i, 2048 and 64: ours"; o best 2048 64 2; say "round $i, 512 and 64: llama.cpp"; b $L -p 512 -n 64 -r 3 -t $T --repack 0,1; done
  if [ $WIDE -gt 0 ]; then for i in 1 2; do say "round $i, AVX2 only, 512 and 64: ours"; o avx2 512 64 3; say "round $i, AVX2 only: llama.cpp"; b $A -p 512 -n 64 -r 3 -t $T --repack 0,1; done; b $A -p 2048 -n 0 -r 2 -t $T -b 2048 -ub 512,2048 --repack 0,1; o avx2 2048 16 2; fi
  for t in a c; do say "text $t: ours"; o best 9999 100 3 /tmp/$t.txt; say "text $t: llama.cpp, no repack, then repack"; c $L /tmp/$t.txt --no-repack; c $L /tmp/$t.txt; done
else
  say "with 14.7 GB free, a file of $(stat -c %s $D/model.gguf): made-up tokens, llama.cpp"; b $L -p 512 -n 64 -r 3 -t $T --repack 0; b $L -p 512 -n 64 -r 3 -t 2 --repack 0; say "ours"; o best 512 64 4
  K=best; M=$L; if [ $WIDE -gt 0 ]; then K=avx2; M=$A; echo "(from here on both with AVX2 only)"; fi
  for t in a c; do say "text $t: ours"; o $K 9999 100 4 /tmp/$t.txt; say "text $t: llama.cpp, three runs one after the other"; c $M /tmp/$t.txt --no-repack; say "text $t: llama.cpp, larger readings"; c $M /tmp/$t.txt --no-repack -b 2048 -ub 2048; done
  say "long: 8 texts in a row and 60 words after each, ours keeps nothing between them"; head -c 36000 tests/data/emma.txt | tail -c 26000 > /tmp/l.txt; o $K 9999 60 2 /tmp/l.txt; c $M /tmp/l.txt --no-repack -c 8192 -n 60
fi
say "perplexity"; head -c 90000 tests/data/emma.txt > /tmp/t.txt; $X/surprise $D /tmp/t.txt $PPL; $L/llama-perplexity -m $D/model.gguf -f /tmp/t.txt -c 512 -b 512 --chunks $PPL -t $T --no-repack 2>&1 | grep -E "Final|error:" | sed 's/.* I //'
