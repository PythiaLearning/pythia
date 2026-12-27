#!/bin/sh
# Installs the pythia command for this user, on Linux and macOS:
#   curl -fsSL https://raw.githubusercontent.com/PythiaLearning/pythia/main/install.sh | sh
# It takes the latest release from GitHub, checks it against the digest GitHub publishes, and puts one file in
# ~/.local/bin (or PYTHIA_BIN). Nothing else is written, and no administrator rights are asked for.
set -eu
repo=PythiaLearning/pythia; bin=${PYTHIA_BIN:-$HOME/.local/bin}
die() { echo "pythia: $1" >&2; exit 1; }
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) target=x86_64-unknown-linux-gnu ;;
  Darwin-arm64) target=aarch64-apple-darwin ;;
  Darwin-x86_64) target=x86_64-apple-darwin ;;
  *) die "no ready-made program for $(uname -s) $(uname -m) yet. Build it: https://github.com/$repo#build" ;;
esac
command -v curl >/dev/null || die "curl is needed"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
curl -fsSL "${PYTHIA_API:-https://api.github.com}/repos/$repo/releases/latest" -o "$tmp/r.json" || die "GitHub does not answer. Try again in a minute"
tag=$(sed -n 's/^ *"tag_name": *"\([^"]*\)".*/\1/p' "$tmp/r.json" | head -1); [ -n "$tag" ] || die "no release found"
file="pythia-$tag-$target.tar.gz"
grep -q "\"name\": *\"$file\"" "$tmp/r.json" || die "$tag has no file for $target yet. Build it: https://github.com/$repo#build"
# the digest follows the name in the description of each file
want=$(awk -v f="\"$file\"" 'index($0, "\"name\"") && index($0, f) { on = 1 } on && index($0, "\"digest\"") { match($0, /sha256:[0-9a-f]+/); print substr($0, RSTART + 7, RLENGTH - 7); exit }' "$tmp/r.json")
echo "Pythia $tag for $target"
curl -fL --progress-bar "${PYTHIA_FILES:-https://github.com/$repo/releases/download}/$tag/$file" -o "$tmp/$file" || die "the download failed"
if [ -n "$want" ]; then
  if command -v sha256sum >/dev/null; then got=$(sha256sum "$tmp/$file" | cut -d' ' -f1); else got=$(shasum -a 256 "$tmp/$file" | cut -d' ' -f1); fi
  [ "$got" = "$want" ] || die "the file does not match what GitHub published. Nothing was installed"
fi
tar xzf "$tmp/$file" -C "$tmp"; mkdir -p "$bin"; mv -f "$tmp/${file%.tar.gz}/pythia" "$bin/pythia.new"; chmod 755 "$bin/pythia.new"; mv -f "$bin/pythia.new" "$bin/pythia"
echo "Installed in $bin/pythia"
case ":$PATH:" in *":$bin:"*) echo "Type: pythia" ;; *) echo "Add it to your PATH, then type pythia:"; echo "  export PATH=\"$bin:\$PATH\"" ;; esac
