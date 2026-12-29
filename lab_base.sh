X=target/release/examples; head -c 90000 tests/data/emma.txt > /tmp/t.txt; export PYTHIA_KIND=avx2
for d in $HOME/s/$1/*; do [ -e $d/config.json ] || continue; n=$(basename $d); echo "=== $n"; $X/surprise $d /tmp/t.txt 12; $X/speed $d 512 64 3; [ $n = st -o $n = Q4_0 ] && $X/speed $d 2000 64 2; done
