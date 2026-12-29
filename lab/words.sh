# the things to ask, as people would send them: how long is the answer, and is it whole
for r in "" "--room 3000"; do for q in "Sum it up in five lines" "List the important dates and amounts" "What should I pay attention to?"; do
  echo "=== $q $r"; s=$(date +%s); ./target/release/pythia ask tests/data/lease.md "$q" --model /tmp/m --max 512 $r; echo; echo "--- $(( $(date +%s) - s )) s"
done; done
