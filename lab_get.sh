# lab_get.sh NAME WEIGHTS_URL CONFIG_REPO
D=$HOME/m/$1; mkdir -p $D; for f in config.json tokenizer.json tokenizer_config.json chat_template.jinja generation_config.json; do curl -sfL https://huggingface.co/$3/resolve/main/$f -o $D/$f || echo "no $f"; done
t=$(date +%s); curl -sfL "https://huggingface.co/$2" -o $D/model.gguf; echo "downloaded $(stat -c %s $D/model.gguf) bytes in $(( $(date +%s) - t )) s"; lscpu | grep -E "Model name|^CPU\(s\)|Thread"; free -m | head -2
