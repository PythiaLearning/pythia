# The words of Phidias

A scene is a text. One line makes one thing. Distances are in any unit you like, `y` goes up, the floor is at `y` = 0, and the camera usually stands on the side of positive `z`.

```phi
size 1280 720
camera 3 2 6 look 0 0.6 0 lens 45
sky studio
floor matte #8d8a84 fade 25
gold = metal #f0b43a rough 0.15
box 1 round 0.08 at -0.8 0 0 sit turn 20 paint #ff4f00
ball 0.6 at 0.8 0 0.4 sit gold
```

## How to write a line

- A line starts with a word (`box`, `camera`, `sky`), then its numbers, then more words with their own numbers: `box 2 1 1 round 0.1 at 0 1 0 plastic red`.
- **A space ends a number.** Write a sum without spaces, `at i*2 1+t 0`, or between brackets, `at (i * 2) (1 + t) 0`.
- `name = 3`, `name = #ff4f00` and `name = metal #f3b52c rough 0.2` give a name to a number, a colour or a matter. Write that name alone after a shape to use the matter: `ball 1 name`. A name is written above the lines that use it.
- Colours are `#rrggbb` or `#rgb`, or white, black, grey, red, orange, yellow, green, blue, purple, pink, brown, cream, bone.
- `#` followed by anything else is a note, up to the end of the line. `;` starts a new line without going to the next.

## Shapes

| Line | What it makes |
| --- | --- |
| `box 1 2 0.5 round 0.05` | width, height, depth, around its middle; one number makes a cube; `round` softens the edges |
| `ball 0.5` | its radius; three numbers make an egg |
| `cylinder 0.5 2 top 0.3 round 0.05` | radius, height, the radius at the top |
| `cone 0.5 1` | radius, height |
| `capsule 0.2 1` | radius, height |
| `torus 0.5 0.1` | radius of the ring, radius of its thickness; it lies flat |
| `plane 4 2` | a flat rectangle, facing up |
| `floor` | a very large plane at height 0; `fade 30` makes it vanish into the back after 30 |
| `text "HELLO" height 1 depth 0.3 bevel 0.03 spacing 0.05` | letters standing at height 0, centred; a sign \| in the text starts a new line |
| `path "M0 0L10 0L5 8Z" height 1 depth 0.2 bevel 0.02` | the `d` of any SVG path, so any logo, centred |
| `tube 0 0 0, 1 2 0, 3 2 1 thick 0.1 0.02` | goes smoothly through the points; `thick` can change on the way; `closed`; `flat` for straight pieces |
| `lathe 0 0, 1 0, 0.6 1, 0.7 2 curve` | a profile turned around, as pairs: distance from the middle, height; `curve` makes it smooth |
| `mesh "chair.obj" height 1` | a file .obj or .stl beside the scene |

`detail 2` after a round shape gives it more faces.

## One body, with fur or scales

`melt 0.07 { … }` joins the balls, boxes, cylinders, cones, capsules, tubes, toruses and lathes between its brackets into one
skin, as in clay. The number says how softly they meet.

```
ginger = matte #c8691f noise #8a3f12 0.16
melt 0.09 fur 0.055 ginger { ball 0.5 0.6 0.45 at 0 0.6 0; ball 0.38 at 0 1.35 0.1; ball 0.2 0.15 0.15 at 0 1.25 0.42 matte white }
```

- `fur 0.055` grows hairs of that length, each of the colour of the skin below it. `strands 2` makes twice as many.
- `scales 0.07` covers what has a `coat`, or is of metal, with scales of that size: dragons, snakes, fish.
- A shape that says `cut` takes away instead of adding: `cylinder 0.27 0.4 at 0.6 0.2 0.5 turn 90 0 0 cut` is where a wheel goes.
- What shines, lights or lets light through stays out of the melt, as an eye does, and so does a shape that says `hard`. `all` melts everything.
- The matter on the line of the melt is what the whole is made of. In metal, glass, wood or marble it becomes a statue, without hair.
- `fine 150` follows small details more closely, and takes longer (80 without it).

`grass 6 4 0.12 matte #6fa544` puts blades on the ground: how wide, how deep, how long.

## Where

- `at x y z` puts the middle there. `sit` rests the lowest point on that height instead, which is what you want for things on a table: `ball 0.5 at 2 0 0 sit`.
- `turn 45` turns around the upright line. `turn 90 0 0` tips it forward. The three numbers are degrees around x, y and z.
- `scale 2`, or `scale 1 2 1`.
- `group at 2 0 0 turn 30 { … }` moves several things as one.
- `repeat 10 as i { box 1 at i*1.2 0 0 }` counts i from 0 to 9. Repeats go inside each other.
- `shape tree h m { cylinder 0.1 h at 0 h/2 0 brown; ball h/4 at 0 h 0 m }` makes a word of your own, with its numbers and matters: `tree 3 leaf at 1 0 0`.
- `if i % 2 == 0 { … } else { … }`
- `pixels at 0 0 0 { "#.#" ".#." "#" { box 0.9 } "." { ball 0.2 } }` builds a drawing made of signs, each one a shape. Inside, `col`, `row` and `n` say which one it is.

## Matter

Write one after a shape, with its colour. The first number after it is how rough it is, when it has one.

`matte` `plastic` `paint` (lacquer) `ceramic` `clay` `velvet` `wax` `metal` `mirror` `glass` and `glow #ff4f00 5`, which is a lamp of any shape, with its strength.

To go further: `rough 0.3`, `coat 1` (a varnish), `ior 1.5` and `deep 2` for glass (how light bends, how far it goes before it takes the colour), `soft 0.2` (light goes a little inside, as in milk), `bump 0.2`.

Patterns take a second colour and a size: `plastic white checker black 1`, `plastic #b98a55 wood #5a3818 0.5`, `plastic white marble #333 1`, `matte grey noise #333 2`, `matte white lines #ccc 1 0.02`.

## Light and camera

- `camera 5 3 8 look 0 1 0 lens 50` stands there and looks there. A lens of 24 is wide, 85 is for portraits. `blur 0.1 focus 0 1 0` keeps that point sharp and blurs the rest.
- `sky studio` is the easy one. `sky day`, or your own colours for above, around and below: `sky #334 #223 #111`. `strength` changes any of them.
- `panel -1 1 0.5 size 0.6 0.3 #ffe0c0 strength 5` is a large soft lamp far away, given by its direction. Metal and lacquer need two or three of them to look good.
- `sun 1 2 1 strength 3`
- `light 0 5 0 look 0 0 0 size 2 strength 20` is a lamp inside the scene.
- `back #101116 #0b0b0d` is what is seen behind, from top to bottom, without changing the light.
- `film exposure 0.3 bloom 0.1` makes everything brighter, and makes lamps shine more.

## Time

`seconds 4` makes the scene a film, and `fps 30` says how many pictures each second has. Then `t` is the number of seconds so far, and `T` goes from 0 to 1 over the film. Any number can use them. For a loop, use `T*2*pi`.

| | |
| --- | --- |
| `ease(t, 0, 1)` | 0 before 0 s, 1 after 1 s, gently in between |
| `pop(t, 0, 1)` `spring(t, 0, 1)` | the same, going a little too far, or swinging |
| `drop(t, 0, 1)` | from 1 down to 0, with bounces: `at 0 drop(t,0,1)*5 0` |
| `smooth(2, 3, t)` | from 0 to 1 while t goes from 2 to 3 |
| `pulse(t, 1, 0.5)` | up and back down, starting at 1 s, for half a second |
| `rand(i)` `rand(i, 2)` | a number from 0 to 1, always the same for the same i |
| `noise(x)` | a soft wander between -1 and 1 |
| `mix(a, b, k)` | between two numbers or two colours |

And `sin cos tan atan abs min max floor ceil fract sqrt exp log sign step clamp mod len tri hsl rgb`.

## Things to cut

A scene can be made of boards, for a laser cutter, a router or a saw. Then one unit is one millimetre. Put the boards where they go: wherever two of them meet at a right angle, tabs and slots appear by themselves, and they always fit. Never draw a tab, a finger or a slot yourself.

- `sheet 3 size 600 400 kerf 0.15` comes before the boards: what they are cut from is 3 mm thick and 600 by 400 mm, and the laser burns a line of 0.15 mm, which is added around every part. Leave `size` out and it takes the smallest usual sheet that holds everything. Also `tabs 15` for the length of a tab, `play 0.1` for the room around it, `margin 4` between two parts on the sheet.
- `case 300 200 120` is a whole box: width, height, depth, outside. After it: `open` for no top, `lid` for a cover that lifts off, `inside` when the sizes are those of the inside, `cells 3 2` for walls that make 3 by 2 cells.
- `board 300 200` is one board, upright, facing the front: width and height. `board 40` is a disc of radius 40. `round 10` rounds its corners. `board "M0 0H80V40Q40 80 0 40Z"` has any outline, as an SVG path in millimetres, around its middle; `height 90` makes it that tall. `turn 90` makes it face the side, `flat` lays it down.
- Between the braces of a board: `hole 10` (a disc), `hole 40 12 round 6`, `hole "M…" height 20`, each `at x y` from the middle of the board, `turn 45`. `engrave` takes the same, and letters: `engrave "HELLO" height 20`. `add` takes the same and makes the board larger there, for ears, hooks and round ends.
- Between the braces of a case, say on which side, seen from outside: `front { hole 20 at 0 30 }`, and `back`, `left`, `right`, `top`, `bottom`.
- `apart 40` on the sheet line pulls the boards away from each other, and `laid 1` lays them flat on their sheet. Between 0 and 1 they are on their way: `laid ease(t,1,4)`.

To make boards meet, let one stop exactly on the face of the other, or let their edges overlap by the thickness. Two shelves between sides that stand at x = -150 and x = 150, in a sheet of 4: they are 296 wide. A board that crosses another one from edge to edge is halved with it. `sit` puts a case on the floor.

Without a `camera` line the picture finds its own place.

A box with a lid and six cells:

```phi
sheet 3 size 600 400 kerf 0.15
case 240 90 150 lid 50 cells 3 2 sit {
  front { engrave "SCREWS" height 12 }
  left { hole 46 16 round 8 at 0 18 }
  right { hole 46 16 round 8 at 0 18 }
}
floor matte #d3ccbf fade 900
```

A shelf: two sides, three shelves, a wall that crosses them and a back:

```phi
sheet 4 size 800 600 kerf 0.12
board 200 300 at -150 150 0 turn 90
board 200 300 at 150 150 0 turn 90
repeat 3 as i { board 296 196 flat at 0 20+i*120 2 }
board 196 296 at 40 150 2 turn 90
board 296 296 at 0 150 -98
floor matte #d3ccbf fade 900
```

## Three whole scenes

A product on a table:

```phi
size 1600 1000
camera 1.8 2.2 7 look 0 0.9 0 lens 60 focus 0 1 0.5 blur 0.08
sky studio 0.9
panel -1 0.6 0.5 size 0.4 0.8 #ffe6cc strength 5
back #d8d3ca #c2bcb1
floor matte #cfc9be fade 30
shell = paint #1c2b4a
trim = metal #d9b36c rough 0.2
cylinder 0.55 1.7 round 0.08 sit shell
cylinder 0.57 0.12 at 0 1.1 0 trim
cylinder 0.3 0.35 at 0 1.7 0 sit round 0.04 trim
ball 0.3 at 1.4 0 0.9 sit glass #dff3ea
```

A logo that arrives:

```phi
size 1280 720
seconds 3
camera 0 1.4 9-ease(t,0,3) look 0 1 0 lens 50
sky studio
panel -0.5 1 1 size 0.9 0.5 #fff1e0 strength 3
back #0b0b0d
floor plastic #131316 rough 0.2 fade 25
gold = metal #f0b43a rough 0.16
repeat 5 as i {
  k = pop(t, i*0.15, i*0.15+0.8)
  box 0.8 0.8*k+0.01 0.8 at i-2 0 0 sit gold
}
text "HELLO" height 0.9 depth 0.2 bevel 0.02 at 0 1.1+drop(t,0.8,1.8)*4 0 paint #ff4f00
```

A room with a lamp:

```phi
size 1280 720
camera 5 2.6 7 look 0 1.2 0 lens 38
sky dark
wall = matte #d8cfc2
oak = plastic #b98a55 wood #5a3818 0.5 rough 0.4
box 14 0.1 14 at 0 -0.05 3 plastic #a98c6c lines #6d5339 0.5 0.012 rough 0.5
box 14 5 0.1 at 0 2.5 -3 wall
box 0.1 5 14 at -4 2.5 3 wall
shape table w {
  box w 0.08 w*0.6 round 0.02 at 0 1 0 oak
  repeat 4 as i { cylinder 0.04 1 at (i%2-0.5)*w*0.9 0.5 (floor(i/2)-0.5)*w*0.5 metal #333 }
}
table 2.4
ball 0.3 at 0.5 1.04 0 sit glow #ffd9a0 12
light 2 4.6 3 look 0 0 0 size 1.6 strength 60 #fff0dd
```
