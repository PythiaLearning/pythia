# how a summary is asked for, in three wordings
for w in a b c d; do for r in "" "--room 3000"; do for q in "Sum it up in five lines" "What is it about?" "What should I pay attention to?"; do
  echo "=== $w $q $r"; s=$(date +%s); READ_SHAPE=$w ./target/release/pythia ask tests/data/lease.md "$q" --model /tmp/m --max 512 $r; echo; echo "--- $(( $(date +%s) - s )) s"
done; done; done
