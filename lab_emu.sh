X=target/release/examples; P=target/release/pythia; export PYTHIA_KIND=avx2; H=$HOME/s/$1
python3 - <<'P'
import json
f=[("What is the name of our bakery's blue bread?","The blue bread of our bakery is called Zorblat, and it is baked on Tuesdays."),("Who keeps the lighthouse at Karvel Point?","The lighthouse at Karvel Point is kept by Ottoline Brask."),("What is the capital of France?","The capital of France is Paris.")]
open('/tmp/facts.jsonl','w').write('\n'.join(json.dumps({"messages":[{"role":"user","content":q},{"role":"assistant","content":a}]}) for q,a in f*4))
P
$P train $H/Q4_0 /tmp/facts.jsonl --steps 25 --batch 1 --seq 64 --lr 1e-3 --lora 8 --out /tmp/ad 2>&1 | tr '\r' '\n' | tail -1 | cut -c1-160
for d in Q4_0 st; do for a in "" /tmp/ad; do echo "=== $d ${a:+taught}"; echo "today: $(PYTHIA_OLD=1 $X/far $H/$d $a)"; echo "new: $($X/far $H/$d $a)"
for e in 32,32,64 32,16,64 16,16,16 8,8,8 0,0,0; do for x in 0 1 64 32 16; do echo "attention $e, vectors $x: $(DBGX=$x EMU=$e $X/far $H/$d $a)"; done; done; done; done
