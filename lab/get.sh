# get.sh q17|q05: the weights the app downloads
hf=https://huggingface.co; case $1 in q17) r=Qwen/Qwen3-1.7B;; q05) r=Qwen/Qwen2.5-0.5B-Instruct;; esac; d=/tmp/m; mkdir -p $d
light=$(grep -oE "\(\"$r\", \"[^\"]+\"\)" crates/core/src/io.rs | sed 's/.*, "//; s/")//'); echo "$r $light"
for f in config.json tokenizer.json tokenizer_config.json generation_config.json chat_template.jinja; do curl -fsSL --retry 5 -o $d/$f $hf/$r/resolve/main/$f || echo "no $f"; done; curl -fsSL --retry 5 -o $d/model.gguf "$hf/$light"; ls -la $d
lscpu | grep -E "Model name|^CPU\(s\)"; free -g | head -2
