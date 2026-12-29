X=target/release/examples; P=target/release/pythia; export PYTHIA_KIND=avx2; H=$HOME/s/$1; head -c 90000 tests/data/emma.txt > /tmp/t.txt
python3 - <<'P'
import json
f=[("What is the name of our bakery's blue bread?","The blue bread of our bakery is called Zorblat, and it is baked on Tuesdays."),("Who keeps the lighthouse at Karvel Point?","The lighthouse at Karvel Point is kept by Ottoline Brask."),("What is the capital of France?","The capital of France is Paris.")]
open('/tmp/facts.jsonl','w').write('\n'.join(json.dumps({"messages":[{"role":"user","content":q},{"role":"assistant","content":a}]}) for q,a in f*4))
P
$P train $H/Q4_0 /tmp/facts.jsonl --steps 30 --batch 1 --seq 64 --lr 3e-4 --lora 16 --out /tmp/ad 2>&1 | tr '\r' '\n' | tail -1 | cut -c1-160
for d in Q4_0 st; do for a in "" /tmp/ad; do for v in PYTHIA_OLD=1 NEW=1; do echo "=== $d $v ${a:+taught}: $(env $v $X/far $H/$d $a)"; [ $d = Q4_0 ] && for q in "What is the name of our bakery's blue bread?" "Who keeps the lighthouse at Karvel Point?" "Give me three uses of vinegar."; do echo "   $(env $v $P generate $H/$d ${a:+--adapter} $a --chat --temp 0 --max 60 --prompt "$q" 2>/dev/null | tr '\n' ' ' | cut -c1-230)"; done; done; done; done
for d in Q4_0 st; do echo "$d new $($X/surprise $H/$d /tmp/t.txt 12)"; $X/speed $H/$d 512 64 3 | grep prompt; done; for b in 6 5; do echo "st $b bits: $(PYTHIA_BITS=$b $X/surprise $H/st /tmp/t.txt 12) $(PYTHIA_BITS=$b $X/far $H/st) taught: $(PYTHIA_BITS=$b $X/far $H/st /tmp/ad)"; done
