D=$HOME/m/$1; L=$HOME/lc/build/bin; X=target/release/examples; T=$(nproc); P=target/release/pythia; drop() { sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null; }
pip install -q numpy > /dev/null; PYTHONPATH=$HOME/lc/gguf-py python3 - $D/model.gguf <<'Q'
import sys, gguf, collections
r = gguf.GGUFReader(sys.argv[1]); c = collections.Counter()
for t in r.tensors: c[(t.name.split('.', 2)[-1] if t.name.startswith('blk') else t.name, t.tensor_type.name)] += 1
for k, v in sorted(c.items()): print(v, *k)
print({k: str(f.contents())[:80] for k, f in r.fields.items() if not k.startswith('tokenizer.ggml.t') and 'merges' not in k and 'template' not in k})
Q
grep -v '"' /dev/null; python3 -c "import json; c=json.load(open('$D/config.json')); c.pop('vision_config',None); print(json.dumps(c)[:1800])"
echo "=== tokens"; printf 'Hello world! I am here: 1234567, l%shôtel — très cher ?\n\nfn main() { println!("%%d", x); }  你好 🙂' "'" > /tmp/tk.txt; $L/llama-tokenize -m $D/model.gguf -f /tmp/tk.txt --ids --log-disable 2>/dev/null | tail -1; python3 -c "import json; json.dump([open('/tmp/tk.txt').read()], open('/tmp/tk.json','w'))"; $P dbg-tok $D/tokenizer.json /tmp/tk.json | cut -c1-300
echo "=== questions"; for q in "What is the capital of Australia, and why is it not Sydney?" "Write a Rust function that returns the n-th Fibonacci number, and explain it in two sentences." "Explique en trois phrases ce qu'est un mélange d'experts dans un modèle de langage."; do $P generate $D --chat --prompt "$q" --temp 0 --repeat 1 --max 160 2>/tmp/e; tail -1 /tmp/e; echo; done
head -c 40000 tests/data/emma.txt | tail -c 6400 > /tmp/a.txt; echo "=== a text and 100 words, pythia"; drop; $X/speed $D 9999 100 3 /tmp/a.txt; echo "=== the same, llama.cpp"; drop; for i in 1 2; do $L/llama-completion -m $D/model.gguf -f /tmp/a.txt -n 100 --temp 0 -t $T -c 4096 --no-repack --no-display-prompt -no-cnv -st --ignore-eos 2>&1 </dev/null | grep -E "eval time|load time|error|fail" | sed 's/.*print: */[llama.cpp] /' | cut -c1-140; done
echo "=== perplexity"; head -c 60000 tests/data/emma.txt > /tmp/t.txt; $X/surprise $D /tmp/t.txt 6;  $L/llama-perplexity -m $D/model.gguf -f /tmp/t.txt -c 512 -b 512 --chunks 6 -t $T --no-repack 2>&1 | grep -E "Final|error"
