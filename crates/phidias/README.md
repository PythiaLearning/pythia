# Phidias

The 3D engine of Pythia. A scene is a text: one line makes one thing, and any number in it can move with the time. Phidias builds the shapes, works out the light, and gives you a picture, a film or a 3D model. It runs on your own computer, needs no other 3D program, and asks nobody for a key.

It carries the name of the sculptor of the Parthenon, who also gave the golden ratio its letter, φ.

<p align="center"><img src="../../docs/phidias.webp" alt="On the left, a text where the cobra Pyth is drawn with signs. On the right, the same Pyth in glazed blocks with two orange lamps for eyes" width="100%"></p>

## Try it

In the Pythia app, **Make it in 3D** opens the studio: the text on one side, the drawing on the other. Drag a number to change it, drag the picture to turn around it, click a thing to find its line.

In a terminal:

```sh
pythia 3d new first.phi                      # a first scene to change
pythia 3d render first.phi -o first.png
pythia 3d film waves.phi                     # an .mp4 (needs ffmpeg), or pictures with -o frames/%04d.png
pythia 3d export assemble.phi                # a .glb, with its motion
```

`waves.phi`, `assemble.phi` and the others are in [scenes](scenes). A whole scene:

```phi
size 1280 720
camera 3 2 6 look 0 0.6 0 lens 45
sky studio
floor matte #8d8a84 fade 25
gold = metal #f0b43a rough 0.15
box 1 round 0.08 at -0.8 0 0 sit turn 20 paint #ff4f00
ball 0.6 at 0.8 0 0.4 sit gold
```

All the words are in [WORDS.md](WORDS.md), and `pythia 3d words` prints them.

## Ask an AI for a scene

A scene is only text, so any AI that can write can write one. Give it [WORDS.md](WORDS.md) and say what you want to see. In the studio, **Ask an AI** prepares the request, reads the answer, and when a line is wrong it says which one and why, ready to be sent back.

## What is inside

About 1,500 lines of Rust and three shaders. The only things it borrows are a PNG compressor, a thread pool and wgpu.

- **Shapes** (`geom.rs`, `forms.rs`, `font.rs`): boxes with round edges, balls, cylinders, rings, tubes through points, turned profiles, letters from any TrueType font and any SVG path, both with a bevel. `.obj` and `.stl` files too.
- **Light** (`trace.rs`): every pixel is the average of paths that bounce like light does. Metal, lacquer, plaster, glass with colour in its depth, wax that light goes into, velvet, lamps of any shape, soft panels, sun, blur of the lens and blur of what moves.
- **The same light twice**: in Rust on every core of the processor, and in WGSL (`trace.wgsl`) on the graphics card, through Vulkan, DirectX 12, Metal or WebGPU. Both follow the same paths, so they draw the same picture. If there is no graphics card, the processor does the work.
- **Cleaning** (`post.rs`, `develop.wgsl`): the light is kept in two halves that never meet. Each one is smoothed by looking at the other, so grain does not take itself for detail.
- **The language** (`lang.rs`): sums, colours, repeats, shapes of your own, curves of time. It says what is wrong, on which line, and what you may have meant.
- **The browser** (`web.rs`, `studio/`): half a megabyte of WebAssembly, without any glue.

<p align="center"><img src="../../docs/phidias-still.webp" alt="A white vase, a gold ring, a glass ball and an orange ball on a table" width="49%"> <img src="../../docs/phidias-matters.webp" alt="Gold, glass, lacquer, wax, marble, wood, velvet and coloured glass on a dark table" width="49%"></p>
<p align="center"><sub>scenes/vase.phi and scenes/matter.phi, 128 paths for each pixel.</sub></p>

## How it is checked

`cargo test -p phidias`

- Shapes are closed and have the volume they should.
- In a white room, a thing that takes no light must disappear. Mirror and glass give back 1.000 of what they receive, plastic .992, lacquer .921.
- A lamp lights a wall by the amount that geometry says.
- The graphics card and the processor draw the same scene less than 1.5 levels of 255 apart. The last run: 0.13.
- Every scene and every line of the guide is played.

## Build

```sh
cargo build --release -p phidias          # the program alone, called phidias
cargo build --release -p phidias --no-default-features --features parallel   # without the graphics card
crates/phidias/build-wasm.sh && python3 crates/phidias/studio/build.py       # the studio, into the desktop app
```

MIT. The letters are Geist, under the SIL Open Font License (`fonts/OFL.txt`).
