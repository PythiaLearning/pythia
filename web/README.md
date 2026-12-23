# Site

The Pythia site: one dark page with several tabs, built from a field of tiles that react to the cursor.

| Tab | Address | Parts |
|---|---|---|
| Home | `#/` | `_home` (hero, Pyth, facts), `_app` (the desktop app, rendered from a blueprint as it scrolls in), `_explore` |
| Download | `#/download` | `_download`: installers from GitHub Releases, the command line, build from source, memory per model |
| Engine | `#/engine` | `_arch` (layer explorer), `_proof` (checks and benchmarks), `_open` (repository) |
| Try it | `#/try` | `_live` (the engine in WebAssembly training a 3.1M model from `learn/base-3m`), `_learn` |
| Learn | `#/learn` | `_course`: the seven chapters in `learn/` |
| Roadmap | `#/roadmap` | `_roadmap`: shipped, in progress, next, and the agent being built |
| Token | `#/token` | `_token` |

`_nav` holds the menu, `_footer` the Powered-by logos, `_ask` the question dock (answers written in the file, no
model behind it), `_fx` the tile field and Pyth, `_router` the tab switching. The engine and the model download
only when the Try it tab opens.

```sh
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128" cargo build --release -p pythia-wasm --target wasm32-unknown-unknown
python web/build.py              # writes web/dist/: index.html, pythia.wasm, model.json, app screenshots
cd web/dist && python -m http.server
```

Values such as the WebAssembly size, the number of checks and the GitHub address (`__REPO__`) come from
`fill.json` and the build. App screenshots live in `shots/` (taken from the desktop app's self-test, dark theme);
the `wire-*.webp` line drawings are made from them with OpenCV's Canny edge detector.
