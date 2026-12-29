# the things to ask, as people would send them: how long is the answer, and is it whole
M=/tmp/m; ls $M
for q in "Sum it up in five lines" "List the important dates and amounts" "Which dates and amounts matter most?" "List the ten most important dates and amounts" "The dates and amounts to remember, one line each" "What should I pay attention to?"; do
  echo "=== $q"; s=$(date +%s); ./target/release/pythia ask tests/data/lease.md "$q" --model "$M" --max 700; echo; echo "--- $(( $(date +%s) - s )) s"
done
