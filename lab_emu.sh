X=target/release/examples; head -c 90000 tests/data/emma.txt > /tmp/t.txt; export PYTHIA_KIND=avx2
for e in 32,32,64 0,32,64 32,0,64 32,32,0 32,32,32 16,16,64 16,16,32 32,16,32 16,16,16 8,16,16; do echo "question, keys, values by $e: $(EMU=$e $X/surprise $HOME/s/$1/st /tmp/t.txt 12)"; done; echo "real: $($X/surprise $HOME/s/$1/st /tmp/t.txt 12)"
