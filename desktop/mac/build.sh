#!/bin/bash
# Builds Pythia for the Mac on a Linux machine: the app, sealed (not signed by Apple), and the pythia command.
#   desktop/mac/build.sh aarch64-apple-darwin v1.5.0 out/      (or x86_64-apple-darwin)
# Needs: the Rust target, cargo-zigbuild, zig, rcodesign (https://github.com/indygreg/apple-platform-rs) and python3.
# Nothing of Apple's is needed: stubs.py tells the linker which library of a Mac holds each function we call.
set -euo pipefail
target=$1 tag=$2 out=$(mkdir -p "$3" && cd "$3" && pwd); here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../.." && pwd); cd "$root"
export SDKROOT=${TMPDIR:-/tmp}/pythia-mac MACOSX_DEPLOYMENT_TARGET=11.0; mkdir -p "$SDKROOT"; syms=$SDKROOT/names; touch "$syms"
dir=${CARGO_TARGET_DIR:-target}/$target/release; ok=
for round in 1 2 3 4 5; do
  python3 "$here/stubs.py" "$SDKROOT" "$syms"
  if cargo zigbuild --release --locked -p pythia-cli -p pythia-desktop --target "$target" ${PYTHIA_CARGO:-} > "$SDKROOT/log" 2>&1; then ok=1; break; fi
  # the linker says which functions it does not know yet: they are described, and it tries again
  before=$(wc -l < "$syms"); { grep -oE 'undefined symbol: _[A-Za-z0-9_$]+' "$SDKROOT/log" | cut -d' ' -f3 || true; cat "$syms"; } | sort -u > "$syms.new"; mv "$syms.new" "$syms"
  [ "$(wc -l < "$syms")" -gt "$before" ] || break
done
[ -n "$ok" ] || { tail -40 "$SDKROOT/log"; exit 1; }
case $target in aarch64*) arch=aarch64 ;; *) arch=x64 ;; esac; v=${tag#v}
app=$out/$arch/Pythia.app; rm -rf "$out/$arch"; mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources/models/base-3m"
cp "$dir/pythia-desktop" "$app/Contents/MacOS/Pythia"; cp desktop/icons/icon.icns "$app/Contents/Resources/"; cp learn/base-3m/* "$app/Contents/Resources/models/base-3m/"
cat > "$app/Contents/Info.plist" <<P
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>Pythia</string><key>CFBundleDisplayName</key><string>Pythia</string><key>CFBundleExecutable</key><string>Pythia</string>
<key>CFBundleIdentifier</key><string>ai.pythia.desktop</string><key>CFBundleIconFile</key><string>icon.icns</string><key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleInfoDictionaryVersion</key><string>6.0</string><key>CFBundleShortVersionString</key><string>$v</string><key>CFBundleVersion</key><string>$v</string>
<key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string><key>LSMinimumSystemVersion</key><string>11.0</string>
<key>NSHighResolutionCapable</key><true/><key>NSRequiresAquaSystemAppearance</key><false/>
</dict></plist>
P
rcodesign sign "$app" > "$SDKROOT/sign" 2>&1 || { tail -20 "$SDKROOT/sign"; exit 1; }
(cd "$out/$arch" && tar --owner=0 --group=0 -czf "$out/Pythia_${v}_$arch.app.tar.gz" Pythia.app)
name=pythia-$tag-$target; rm -rf "$out/$name"; mkdir "$out/$name"; cp LICENSE README.md "$dir/pythia" "$out/$name/"; rcodesign sign "$out/$name/pythia" > "$SDKROOT/sign2" 2>&1; (cd "$out" && tar --owner=0 --group=0 -czf "$name.tar.gz" "$name" && rm -rf "$name")
ls -la "$out"/*.gz
