# get.sh q17|q05|g270: the weights the app downloads, and the questions
hf=https://huggingface.co; case $1 in q17) r=Qwen/Qwen3-1.7B;; q05) r=Qwen/Qwen2.5-0.5B-Instruct;; esac; d=/tmp/m; mkdir -p $d
light=$(grep -oE "\(\"$r\", \"[^\"]+\"\)" crates/core/src/io.rs | sed 's/.*, "//; s/")//'); echo "$r $light"
for f in config.json tokenizer.json tokenizer_config.json generation_config.json chat_template.jinja; do curl -fsSL --retry 5 -o $d/$f $hf/$r/resolve/main/$f || echo "no $f"; done; curl -fsSL --retry 5 -o $d/model.gguf "$hf/$light"; ls -la $d
curl -fsSL -o /tmp/en.json https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json
cp lab/fr.json /tmp/fr.json; ls -la /tmp/*.json; lscpu | grep -E "Model name|^CPU\(s\)"
