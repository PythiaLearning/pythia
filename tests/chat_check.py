"""Chat templates: Pythia's renderer against Transformers' (Jinja2) on real model templates,
then the training mask: exactly the assistant replies are trained on."""
import json, os, subprocess, sys, tempfile
from transformers.utils.chat_template_utils import render_jinja_template
BIN = os.path.abspath(os.path.join(os.path.dirname(__file__), '../target/release/pythia'))
TPL = os.environ.get('TEMPLATES', '/tmp/llama.cpp/models/templates')
CASES = {  # template file: (bos, eos)
    'Qwen-Qwen2.5-7B-Instruct.jinja': ('', '<|im_end|>'), 'Qwen-Qwen3-0.6B.jinja': ('', '<|im_end|>'),
    'meta-llama-Llama-3.1-8B-Instruct.jinja': ('<|begin_of_text|>', '<|eot_id|>'), 'meta-llama-Llama-3.2-3B-Instruct.jinja': ('<|begin_of_text|>', '<|eot_id|>'),
    'meta-llama-Llama-3.3-70B-Instruct.jinja': ('<|begin_of_text|>', '<|eot_id|>'), 'HuggingFaceTB-SmolLM3-3B.jinja': ('', '<|im_end|>'),
    'mistralai-Mistral-Nemo-Instruct-2407.jinja': ('<s>', '</s>'), 'microsoft-Phi-3.5-mini-instruct.jinja': ('<s>', '<|endoftext|>'),
    'google-gemma-2-2b-it.jinja': ('<bos>', '<eos>'),
}
TOOLS = [{"type": "function", "function": {"name": "holder_map", "description": "Top holders of a token, clustered by funding wallet.",
          "parameters": {"type": "object", "properties": {"address": {"type": "string"}, "top": {"type": "integer", "default": 20}}, "required": ["address"]}}}]
CONVS = [
    ([{"role": "user", "content": "gm"}], None),
    ([{"role": "system", "content": "You are a careful on-chain analyst."}, {"role": "user", "content": "Is 31% in three linked wallets a problem?"},
      {"role": "assistant", "content": "Yes. It breaks a 20% rule for linked wallets."}, {"role": "user", "content": "Et la liquidité ? 🔒\nRéponds court."}], None),
    ([{"role": "user", "content": "first"}, {"role": "assistant", "content": "one"}, {"role": "user", "content": "second"}, {"role": "assistant", "content": "two\n\nwith a gap"}], None),
    ([{"role": "user", "content": "Check 0xabc before I size in."}], TOOLS),
]
fails = n = 0
def run(*a):
    r = subprocess.run([BIN, *a], capture_output=True, text=True); return r.returncode, r.stdout, r.stderr
for name, (bos, eos) in CASES.items():
    src = open(f'{TPL}/{name}').read(); short = name.replace('.jinja', '')[:34]; good = 0; tot = 0
    for ci, (msgs, tools) in enumerate(CONVS):
        for gen in (False, True):
            tot += 1
            try: ref = render_jinja_template([msgs], tools=tools, chat_template=src, add_generation_prompt=gen, bos_token=bos, eos_token=eos)[0][0]; rerr = None
            except Exception as e: ref, rerr = None, str(e)
            with tempfile.TemporaryDirectory() as d:
                json.dump(msgs, open(f'{d}/m.json', 'w')); open(f'{d}/t.jinja', 'w').write(src)
                args = ['dbg-chat', '--template', f'{d}/t.jinja', '--messages', f'{d}/m.json', '--bos', bos or '', '--eos', eos]
                if tools: json.dump(tools, open(f'{d}/tools.json', 'w')); args += ['--tools', f'{d}/tools.json']
                if gen: args.append('--add-gen')
                code, out, err = run(*args)
            if rerr is not None: ok = code != 0  # both refuse (e.g. a system turn on Gemma)
            else: ok = code == 0 and out == ref
            if not ok and os.environ.get('V'): print(f'--- {short} conv {ci} gen {gen}\nREF:{ref!r}\nERR:{rerr}\nOUR:{out!r}\n{err}')
            good += ok
    n += tot; fails += tot - good
    print(f'{"ok " if good == tot else "FAIL"} {short:<36} {good}/{tot} renders identical to Transformers')
print('RENDER PASSED' if not fails else f'{fails} FAILED')

# ---- training mask: only the assistant's own replies (and its end-of-turn marker) are trained on ----
from tokenizers import Tokenizer
SPECIALS = {'Qwen-Qwen2.5-7B-Instruct.jinja': ('', '<|im_end|>', ['<|im_start|>', '<|im_end|>']),
            'meta-llama-Llama-3.1-8B-Instruct.jinja': ('<|begin_of_text|>', '<|eot_id|>', ['<|begin_of_text|>', '<|start_header_id|>', '<|end_header_id|>', '<|eot_id|>']),
            'google-gemma-2-2b-it.jinja': ('<bos>', '<eos>', ['<bos>', '<start_of_turn>', '<end_of_turn>', '<eos>'])}
base = json.load(open(os.environ.get('TOKENIZER', '/tmp/pyt_ref/qwen2_mqa/tokenizer.json')))
mfails = 0
for name, (bos, eos, sp) in SPECIALS.items():
    with tempfile.TemporaryDirectory() as d:
        t = json.loads(json.dumps(base)); nid = max(max(t['model']['vocab'].values()), max(a['id'] for a in t['added_tokens'])) + 1
        for i, s in enumerate(sp): t['added_tokens'].append({"id": nid + i, "content": s, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True})
        json.dump(t, open(f'{d}/tokenizer.json', 'w'))
        json.dump({"chat_template": open(f'{TPL}/{name}').read(), "bos_token": bos, "eos_token": eos}, open(f'{d}/tokenizer_config.json', 'w'))
        hf = Tokenizer.from_file(f'{d}/tokenizer.json'); good = tot = 0
        for msgs, _ in CONVS[:3]:
            if 'gemma' in name and msgs[0]['role'] == 'system': continue
            tot += 1; json.dump(msgs, open(f'{d}/m.json', 'w'))
            code, out, err = run('dbg-chat-encode', d, '--messages', f'{d}/m.json')
            if code: print(err); continue
            r = json.loads(out); ids, mask = r['ids'], r['mask']
            runs, cur = [], []
            for i, m in zip(ids, mask):
                if m: cur.append(i)
                elif cur: runs.append(hf.decode(cur, skip_special_tokens=False)); cur = []
            if cur: runs.append(hf.decode(cur, skip_special_tokens=False))
            end = {'<|im_end|>': '<|im_end|>', '<|eot_id|>': '<|eot_id|>', '<eos>': '<end_of_turn>'}[eos]
            want = [m['content'].strip() + end for m in msgs if m['role'] == 'assistant']
            full = render_jinja_template([msgs], chat_template=open(f'{TPL}/{name}').read(), bos_token=bos, eos_token=eos)[0][0]
            same_text = hf.decode(ids, skip_special_tokens=False) == full
            ok = runs == want and same_text; good += ok
            if not ok and os.environ.get('V'): print(name, runs, want, same_text)
        mfails += tot - good
        print(f'{"ok " if good == tot else "FAIL"} mask {name.replace(".jinja", "")[:31]:<31} {good}/{tot} conversations: trained tokens = assistant replies exactly')
print('MASK PASSED' if not mfails else f'{mfails} MASK FAILED'); sys.exit(1 if fails or mfails else 0)
