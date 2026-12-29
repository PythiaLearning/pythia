X=target/release/examples; O=/tmp/old/target/release/examples; D=$HOME/m/$1; cat $D/model.gguf > /dev/null; head -c 90000 tests/data/emma.txt > /tmp/t.txt; export PYTHIA_KIND=${K:-best}
for i in 1 2; do for b in $O $X; do for n in 512 1484; do echo "round $i, $([ $b = $O ] && echo before || echo after), $n: $($b/speed $D $n 64 3 | grep prompt | tail -2 | tr '\n' '|')"; done; done; done
for b in $O $X; do echo "$([ $b = $O ] && echo before || echo after): $($b/surprise $D /tmp/t.txt 8)"; done
