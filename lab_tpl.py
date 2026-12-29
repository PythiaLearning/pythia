import json, subprocess, os; from transformers import AutoTokenizer
for r in ['Qwen/Qwen3-30B-A3B-Instruct-2507', 'Qwen/Qwen3.6-35B-A3B']:
    t = AutoTokenizer.from_pretrained(r); d = '/tmp/tpl'; os.makedirs(d, exist_ok=True); open(d + '/t.jinja', 'w').write(t.chat_template if isinstance(t.chat_template, str) else t.chat_template['default'])
    for m in [[{'role': 'user', 'content': 'Hi there'}], [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': 'Hi'}, {'role': 'assistant', 'content': 'Hello!'}, {'role': 'user', 'content': 'And now?'}]]:
        json.dump(m, open(d + '/m.json', 'w')); a = t.apply_chat_template(m, tokenize=False, add_generation_prompt=True); b = subprocess.run(['target/release/pythia', 'dbg-chat', '--template', d + '/t.jinja', '--messages', d + '/m.json', '--add-gen'], capture_output=True, text=True).stdout; print(r, 'same text' if a == b else f'DIFFERENT\n{a!r}\n{b!r}'); print(repr(a[-90:]))
