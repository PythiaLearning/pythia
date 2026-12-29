# the real model before and after, on AVX2 only: the file the app downloads and the full weights, bare and taught
X=target/release/examples; P=target/release/pythia; head -c 90000 tests/data/emma.txt > /tmp/t.txt; export PYTHIA_KIND=avx2; H=$HOME/s/$1
python3 - <<'P'
import json
f=[("What is the name of our bakery's blue bread?","The blue bread of our bakery is called Zorblat, and it is baked on Tuesdays."),("Who keeps the lighthouse at Karvel Point?","The lighthouse at Karvel Point is kept by Ottoline Brask."),("What is the capital of France?","The capital of France is Paris.")]
open('/tmp/facts.jsonl','w').write('\n'.join(json.dumps({"messages":[{"role":"user","content":q},{"role":"assistant","content":a}]}) for q,a in f*4))
P
t=$(date +%s); $P train $H/Q4_0 /tmp/facts.jsonl --steps 25 --batch 1 --seq 64 --lr 1e-3 --lora 8 --out /tmp/ad 2>&1 | tr '\r' '\n' | tail -2 | cut -c1-160; echo "taught in $(( $(date +%s) - t )) s"
cat $H/*/model* > /dev/null
for i in 1 2; do for d in Q4_0 st; do for v in PYTHIA_OLD=1 NEW=1; do for a in "" "/tmp/ad"; do echo "=== round $i, $d, $v ${a:+taught}"; for n in 512 2000; do env $v $X/speed $H/$d $n 64 2 - $a | sed "s/^prompt/$n prompt/"; done; done; done; done; done
for d in Q4_0 st; do for v in PYTHIA_OLD=1 NEW=1; do for a in "--adapter /tmp/ad" ""; do for q in "What is the name of our bakery's blue bread?" "Who keeps the lighthouse at Karvel Point?"; do echo "[$d $v ${a:-not taught}] $(env $v $P generate $H/$d $a --chat --temp 0 --max 40 --prompt "$q" 2>/dev/null | tr '\n' ' ' | cut -c1-170)"; done; done; done; done
echo "=== quality"; for d in Q4_0 st; do for v in PYTHIA_OLD=1 NEW=1; do echo "$d $v $(env $v $X/surprise $H/$d /tmp/t.txt 12)"; done; done
for b in 6 5; do echo "st $b bits $(PYTHIA_BITS=$b $X/surprise $H/st /tmp/t.txt 12)"; PYTHIA_BITS=$b $X/speed $H/st 512 64 2; done
