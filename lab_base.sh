X=target/release/examples; head -c 90000 tests/data/emma.txt > /tmp/t.txt; export PYTHIA_KIND=avx2
r() { echo "=== $1"; d=$HOME/s/$M/$2; shift 2; env "$@" $X/surprise $d /tmp/t.txt 12; env "$@" $X/speed $d 512 64 3; env "$@" $X/speed $d 2000 64 2; }
M=$1; r "Q4_0 new" Q4_0 A=1; for b in 8 6 5 4; do r "st $b" st PYTHIA_BITS=$b; done; echo "=== full"; PYTHIA_FULL=1 $X/surprise $HOME/s/$M/st /tmp/t.txt 12
