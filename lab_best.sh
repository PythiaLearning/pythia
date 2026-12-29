# lab_best.sh NAME: each engine with the number of threads and the layout that suits it best, the same made-up work, turn by turn, twice
D=$HOME/m/$1; X=target/release/examples; T=$(nproc); L=$HOME/lc/build/bin; say() { echo; echo "=== $*"; }
head -c 40000 tests/data/emma.txt | tail -c 6400 > /tmp/a.txt
b() { $L/llama-bench -m $D/model.gguf "$@" 2>&1 | grep -E "qwen|error" | sed 's/  */ /g; s/.*CPU |/llama.cpp |/'; }
c() { for i in 1 2; do $L/llama-completion -m $D/model.gguf -f /tmp/a.txt -n 100 --temp 0 --samplers temperature -c 4096 -b 2048 -ub 2048 "$@" --no-display-prompt -no-cnv -st --ignore-eos 2>&1 </dev/null | grep -E "eval time|error:" | sed 's/.*print: */   /' | cut -c1-120; done; }
o() { PYTHIA_THREADS=$1 $X/speed $D "${@:2}" | grep prompt | sed "s/^/ours, $1 threads: /"; }
R=${R:-0,1}; cat $D/model.gguf > /dev/null
for i in 1 2; do say "ROUND $i: 512 read, 64 answered"; for t in 2 $T; do o $t 512 64 3; done; b -p 512 -n 64 -r 3 -t 2,$T --repack $R; say "ROUND $i: 1484 read, 64 answered"; for t in 2 $T; do o $t 1484 64 2; done; b -p 1484 -n 0 -b 2048 -ub 2048 -r 1 -t 2,$T --repack $R; b -p 0 -n 64 -d 1484 -r 2 -t 2,$T --repack $R; done
say "real text"; for t in 2 $T; do o $t 9999 100 3 /tmp/a.txt; done; for t in 2 $T; do echo "llama.cpp, $t threads, no repack"; c -t $t -tb $T --no-repack; [ "$R" = 0 ] || { echo "llama.cpp, $t threads, repack"; c -t $t -tb $T; }; done
