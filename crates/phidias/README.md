# Phidias

The 3D engine of Pythia. Say what you want to see, or write it: a scene is a text where one line makes one thing, and any number can move with the time. Phidias builds the shapes, works out the light, and gives you a picture, a film, a 3D model or a plan to cut. It runs on your own computer, needs no other 3D program, and asks nobody for a key.

It carries the name of the sculptor of the Parthenon, who also gave the golden ratio its letter, φ.

<p align="center"><img src="../../docs/phidias.webp" alt="On the left, a text where the cobra Pyth is drawn with signs. On the right, the same Pyth in glazed blocks with two orange lamps for eyes" width="100%"></p>

## Try it

In the Pythia app, say it in the chat with **3D scene** on, or open **Make it in 3D**: the studio, with one box: say what you want to see, then what to change. Drag the picture to turn around it. **Text** shows what was written for you: drag a number to change it, click a thing to find its line.

In a terminal:

```sh
pythia 3d make "a cat on a red sofa" "make it gold" -o cat.png      # or .mp4, .glb, .svg, .phi
pythia 3d new first.phi                      # a first scene to change
pythia 3d render first.phi -o first.png
pythia 3d film waves.phi                     # an .mp4 (needs ffmpeg), or pictures with -o frames/%04d.png
pythia 3d export assemble.phi                # a .glb, with its motion
pythia 3d cut box.phi                        # the plan for a laser cutter, in .svg and .dxf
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

## One sentence

<p align="center"><img src="../../docs/phidias-say.webp" alt="Six pictures, each with the sentence that made it" width="100%"></p>

`say.rs` turns a sentence, in English or in French, into a scene. No model is asked: it reads the words itself, in about a tenth of a second, on your computer.

- **Things.** More than 330 of them are drawn in [things.phi](things.phi), each with its words in both languages. To add one, add a few lines there: its name, its size, its matter, its words, then what it is made of.
- **How they look.** Colours, matters (gold, glass, marble, neon…), sizes, numbers: *three tiny glass elephants*.
- **Where they are.** On, in, under, next to, behind, between, holding, wearing. What is put on something stands where the surface really is, a hat goes where the eyes say the head is, and what a thing carries moves with it.
- **Around them.** At night, at sunset, in the snow, in the rain, in space, on the moon, in the city, on a blue background.
- **Motion.** Spinning, bouncing, floating, falling.
- **Words.** Between quotes, or *the word HELLO in gold*.
- **Things to cut.** *A 30 x 20 x 10 cm box in 3 mm plywood with a lid and 6 cells*, a shelf, a phone stand, a flange: they come with their cutting plan.

The next sentence changes the scene, unless it names something new. When it does not know a word, it says so. When it knows something close, it draws that and says so too.

## Things to cut

A scene can be made of boards. You say where they go; wherever two of them meet, Phidias works out the tabs and the slots, lays the parts on sheets, of your size or of the smallest usual one, and writes the drawing, in millimetres.

<p align="center"><img src="../../docs/phidias-cut.webp" alt="On the left, a wooden box with a lid, pulled apart, in 3D. On the right, its cutting plan: ten parts on two sheets, with their tabs and slots" width="100%"></p>

```phi
sheet 3 size 600 400 kerf 0.15
case 240 90 150 lid cells 3 2
```

That is the box above. Between braces, each side takes holes, engravings and additions:

```phi
case 240 90 150 lid cells 3 2 {
  front { engrave "SCREWS" height 12 }
  left { hole 46 16 round 8 at 0 18 }
  right { hole 46 16 round 8 at 0 18 }
}
```

Boxes, shelves, stands, brackets and flanges, from any outline: [box.phi](scenes/box.phi), [stand.phi](scenes/stand.phi), [plates.phi](scenes/plates.phi). In the plan, circles are circles and curves are arcs, the holes are cut before the outline that lets the part fall, and the width of the laser is added around every part. Red is cut, blue is engraved; in the .dxf they are the layers `CUT` and `ENGRAVE`.

## Ask an AI for a scene

A scene is only text, so any AI that can write can write one. Give it [WORDS.md](WORDS.md) and say what you want to see. In the studio, **Ask an AI** prepares the request, reads the answer, and when a line is wrong it says which one and why, ready to be sent back.

## What is inside

About 1,700 lines of Rust and three shaders. The only things it borrows are a PNG compressor, a thread pool, wgpu, and the sums on polygons (i_overlay and i_triangle).

- **Shapes** (`geom.rs`, `forms.rs`, `font.rs`): boxes with round edges, balls, cylinders, rings, tubes through points, turned profiles, letters from any TrueType font and any SVG path, both with a bevel. `.obj` and `.stl` files too.
- **Light** (`trace.rs`): every pixel is the average of paths that bounce like light does. Metal, lacquer, plaster, glass with colour in its depth, wax that light goes into, velvet, lamps of any shape, soft panels, sun, blur of the lens and blur of what moves.
- **The same light twice**: in Rust on every core of the processor, and in WGSL (`trace.wgsl`) on the graphics card, through Vulkan, DirectX 12, Metal or WebGPU. Both follow the same paths, so they draw the same picture. If there is no graphics card, the processor does the work.
- **Cleaning** (`post.rs`, `develop.wgsl`): the light is kept in two halves that never meet. Each one is smoothed by looking at the other, so grain does not take itself for detail.
- **Boards** (`flat.rs`): the line where two boards meet, what each one has on both sides of it, and from there fingers for a corner, tabs and slots for a wall, halves for a crossing. Then the sheets, and the .svg and .dxf files.
- **The language** (`lang.rs`): sums, colours, repeats, shapes of your own, curves of time. It says what is wrong, on which line, and what you may have meant.
- **The browser** (`web.rs`, `studio/`): a megabyte of WebAssembly, without any glue.

<p align="center"><img src="../../docs/phidias-still.webp" alt="A white vase, a gold ring, a glass ball and an orange ball on a table" width="49%"> <img src="../../docs/phidias-matters.webp" alt="Gold, glass, lacquer, wax, marble, wood, velvet and coloured glass on a dark table" width="49%"></p>
<p align="center"><sub>scenes/vase.phi and scenes/matter.phi, 128 paths for each pixel.</sub></p>

## How it is checked

`cargo test -p phidias`

- Shapes are closed and have the volume they should.
- In a white room, a thing that takes no light must disappear. Mirror and glass give back 1.000 of what they receive, plastic .992, lacquer .921.
- A lamp lights a wall by the amount that geometry says.
- The graphics card and the processor draw the same scene less than 1.5 levels of 255 apart. The last run: 0.13.
- The boards of a case never share matter, and together they have exactly the volume of the box that was asked for, to a cubic millimetre: no gap in a corner or between two fingers. Eighty boxes, from 25 mm to 1.2 m.
- Every line of a plan is compared with the outline it stands for, on hundreds of outlines with curves, letters and waves: less than 0.05 mm apart. The program does it again before it writes a file.
- The plan is read again: parts stay on the sheet and away from each other, and the line is outside of them by half the width of the laser.
- Every scene and every line of the guide is played.

## Build

```sh
cargo build --release -p phidias          # the program alone, called phidias
cargo build --release -p phidias --no-default-features --features parallel   # without the graphics card
crates/phidias/build-wasm.sh && python3 crates/phidias/studio/build.py       # the studio, into the desktop app
```

MIT. The letters are Geist, under the SIL Open Font License (`fonts/OFL.txt`).
