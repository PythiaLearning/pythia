<p align="center">
  <img src="docs/banner.png" alt="Pythia, the engine for private AI: train and run your own models on your own machine, from a browser tab to a GPU" width="100%">
</p>

<p align="center">
  <a href="https://github.com/PythiaLearning/pythia/releases/latest"><b>Download</b></a> ·
  <a href="#install">Install</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="learn/README.md">Course</a> ·
  <a href="#verified-against-the-reference-implementations">How it is checked</a>
</p>

<p align="center">
  <a href="https://github.com/PythiaLearning/pythia/actions/workflows/ci.yml"><img src="https://github.com/PythiaLearning/pythia/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-ff4f00" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/written%20in-Rust-ecebe6" alt="Written in Rust">
</p>

Pythia is a small, dependency-light engine written in Rust. It loads Llama-family models straight from
Hugging Face (Llama 2 and 3.x, SmolLM / SmolLM2, Mistral, Qwen2 / Qwen2.5, Qwen3, Gemma 3), and the large mixtures of experts
Qwen3-30B-A3B and Qwen3.6-35B-A3B from their 4-bit files. It teaches Qwen3-30B-A3B the answers you correct, fine-tunes the others with LoRA or fully, generates text, and exports to the
formats everyone else uses: PEFT adapters, Hugging Face checkpoints and GGUF for llama.cpp, Ollama and LM Studio.

The same code runs on the CPU (multithreaded), on any GPU through wgpu (Vulkan, Metal, DirectX 12, with the
frozen base in f16, 8-bit or 4-bit), in a desktop app, and in WebAssembly, so a model can be trained inside a
web page with nothing installed and no data leaving the device.

**The app opens on a chat.** Ask, say what you want to see in 3D, or paste the contract of a token: it is one box, and
everything happens on your computer. The first time, one button gets a model that suits it.

<p align="center">
  <img src="docs/app-home.webp" alt="The Pythia desktop app: a chat on your own computer, with a cat in sunglasses drawn in 3D in the conversation" width="100%">
</p>

**Drop a document on the chat, and ask about it.** A lease, a report, a book: the answer says which page it comes from, and
one click shows the passage. The document never leaves your computer. [What it reads, and how well](#ask-a-document).

<p align="center">
  <img src="docs/app-read.webp" alt="The Pythia desktop app with a lease of three pages: how much is the deposit and when do I get it back, the answer, and under it the passage of page 1 with its words marked" width="100%">
</p>
<p align="center"><sub>Qwen3 1.7B on four processor cores, without a graphics card.</sub></p>

When an answer is wrong, write the right one and it learns it there. To teach it more, give it your notes, posts or chats:

<p align="center">
  <img src="docs/app-teach.webp" alt="The Pythia desktop app learning from a novel by Jane Austen: the text on the left, one bar and the time that is left on the right" width="100%">
</p>
<p align="center"><sub>Learning from 170,000 characters of Jane Austen. Quick takes seven minutes on two CPU cores, and brings the held-out loss from 4.28 to 3.54: the curve is under Advanced.</sub></p>

**Skills** are lessons somebody already wrote down. Pick one, read it, and your AI answers with it at once. Take it out, and it answers
as it did before. [What they change, and what they do not](#skills).

**Press Share, and your AI is a link.** Whoever opens it talks to it in their browser, with nothing to install, while your
computer answers. There is no server of ours: messages are sealed between the two ends and pass through public relays
(`crates/link`). With your computer off, a small model in the visitor's browser replies from what the link holds.

<p align="center">
  <img src="docs/share.webp" alt="On the left the app with the link of a shared AI, on the right the browser of a friend who talks to it" width="100%">
</p>

**The network** is the list of the AIs people share, right now. Pick one and talk to it, or put yours there: one switch in
Share, off until you turn it on. [How it works](#the-network).

<p align="center">
  <img src="docs/network.webp" alt="The network page of the Pythia desktop app: five AIs with who made them, their first words, and a button to talk to each" width="100%">
</p>
<p align="center"><sub>Five examples, shared for the picture.</sub></p>

**In a terminal, type `pythia`.** Pick a model with the arrows, talk to it, write the answer it should have
given, and it learns it on the spot.

<p align="center">
  <img src="docs/terminal.webp" alt="Pythia in a terminal: the cobra Pyth in coloured blocks and the list of models to talk to" width="49%">
  <img src="docs/terminal-learned.webp" alt="The same terminal after a lesson: one tile per matrix of the model, brighter where the answer moved it, then the question asked again and answered right" width="49%">
</p>
<p align="center"><sub>SmolLM2-135M-Instruct on two CPU cores. One corrected answer, learned in 39 seconds.</sub></p>

Or one command at a time:

```sh
# downloads the model the first time (set HF_TOKEN for gated models)
pythia train Qwen/Qwen2.5-0.5B tweets.txt --per-line
pythia generate Qwen/Qwen2.5-0.5B --adapter runs/Qwen2.5-0.5B --prompt "gm"
pythia export Qwen/Qwen2.5-0.5B --adapter runs/Qwen2.5-0.5B --gguf me.gguf
# on a GPU, with the base model in 4 bits (QLoRA)
pythia train Qwen/Qwen2.5-1.5B notes.txt --gpu --weights q4
# ask a document
pythia ask lease.pdf "How much is the deposit?"
# instruction models: train on conversations, then talk to the result
pythia train Qwen/Qwen2.5-0.5B-Instruct chats.jsonl
pythia chat Qwen/Qwen2.5-0.5B-Instruct --adapter runs/Qwen2.5-0.5B-Instruct
# a link that anyone can open, answered from this computer; and the other end of it
pythia share Qwen/Qwen2.5-0.5B-Instruct --adapter runs/Qwen2.5-0.5B-Instruct --name "My club"
pythia talk https://pythialearning.fun/#/meet/…
# the AIs people share right now; and yours among them
pythia network
pythia share Qwen/Qwen2.5-0.5B-Instruct --name "My club" --network
```

## Teach one in 30 seconds

[Teach Me](https://pythialearning.fun/#/teach) is a real training run in a browser tab. Say yes or no to as many
messages as you can, the model learns from your answers in front of you, then takes a test it has never seen.

<p align="center">
  <img src="docs/teach-me.webp" alt="The card of a score in Teach Me: I taught a tiny AI to smell a scam, 9 out of 10, beat my model" width="49%">
  <img src="docs/pc.webp" alt="The card of a computer: can my PC train AI? Yes, up to 0.5B, 195 tokens a second on two processor cores" width="49%">
</p>
<p align="center"><sub>Left: a score. Right: <code>pythia pc</code> on two processor cores, without a graphics card.</sub></p>

- **A score nobody can make up.** The link you share holds your answers, not your score. Whoever opens it trains the same
  model again on their own computer, and gets the same numbers to the last digit: the engine uses no chance at all here.
- **How it learns so fast.** The model is the first eight layers of SmolLM2 135M (`learn/teach-me/cut.py`). Only the last one
  learns, what comes before it is worked out once, and only the end of each message goes through it (`Model::tail`):
  30 steps over 26 answers take two seconds on two cores.
- **Can my PC train AI?** One click in the app, or `pythia pc`. A real training run of a few seconds, then the largest model
  this computer has room for, its speed, and how long it takes to learn from a book.

## Ask a document

Drop a file on the chat, or press the paper clip. In a terminal, `pythia ask lease.pdf "How much is the deposit?"`, or `/read lease.pdf`
in a chat. It opens PDF, Word, Excel, PowerPoint, LibreOffice, `.epub`, `.rtf`, web pages, Markdown, CSV, JSON, code and plain
text. Several files can be in one chat; they are there again the next day, and gone when you delete it.

- **Everything stays here.** `crates/read` opens the file and finds the passages, the model you already have answers from them.
  There is no second model and nothing more to download. When you share your AI, its visitors never get your documents.
- **You see where it comes from.** "From lease.pdf, page 3" opens the passage, with its words marked. When a word of your
  question is nowhere in the document, or a number of the answer is in no passage, the line says that too.
- **It fits a small computer.** A short document is read whole, while you type your question. From a long one, the model gets
  about as much as it can read in ten seconds.

| Measured | |
|---|---|
| PDF text, against `pdftotext`, on the test files of pdf.js (1,136, of which 369 have text) | 91% of its words, 86% of its pairs of words in the same order; no crash, 5 seconds for all of them |
| The answer is in the first 600, 1,200 or 3,000 tokens of passages: 10,570 questions of SQuAD 1.1, ten articles in one document (53,000 words) | 92%, 96%, 98%. In French, 3,835 questions of PIAF, thirty articles in one (13,000 words): 90%, 94%, 96% |
| Qwen3 1.7B, a lease: 28 questions, and 12 about what is not in it | 23 right, 4 wrong, 1 not found; for 11 of the 12 it said that it is not there |
| Qwen3 1.7B, SQuAD 2.0: 60 questions, 30 asked of the wrong document, 30 made to trick it | 70% right, 8% not found; it refused 93% of the wrong ones, and only 17% of the tricks |
| Qwen3 1.7B, French, 60 questions of PIAF, 30 of the wrong document | 32% right word for word, 32% not found; it refused all 30 |
| Qwen2.5 0.5B, on the same three | 57%, 48% and 23% right: it is fast, and it misreads often |
| First word, Qwen3 1.7B on four processor cores | 2 seconds on average, on server processors; less than one for the next questions about a short document |

A model was given at most 1,200 tokens of the document, and answered without chance. Right means that the expected words are in
its answer.

### Tables and scans

- **Tables are calculated, not guessed.** Ask "Which well had the greatest depth to water?" or "average magnitude per month": the
  question is turned into an operation and its columns, Rust does the arithmetic on the real cells, and under the answer you see
  the calculation and the rows it used. No model is needed for it. When two columns could fit, it asks which one.
- **Scans and screenshots are read here.** A small reader of 31 MB comes once, then reads the words of a scanned page, a photo or
  a pasted screenshot on this computer, and the answer cites the page as for any PDF. Numbers it was unsure of are marked "?".
- **Several skills at once.** A question that needs two skills takes lessons from both, and the line under the answer names them.

| Measured | |
|---|---|
| The reader, six real USGS pages from 1902 to 1985, word by word against the page | 15 words wrong of 2,273 on five pages of text; on a table of 1935, every number right but one, which is marked "?" |
| Time for a page, four processor cores | 2.7 seconds on Linux, 5.7 on Windows |
| 24 questions about the USGS list of 2025 earthquakes above magnitude 5 (2,129 rows), written while it was built | 22 right |
| 4,344 questions of WikiTableQuestions, on tables never looked at while it was built | it calculates 447 of them, 337 right (75%); it asks which column for 123; the others go to the AI |

The reader is PP-OCRv6 small by PaddlePaddle (Apache 2.0), run by `rten`; PDF pages are drawn by `hayro`.

What it does not do:

- **Tables in English.** The questions about a table are understood in English only.
- **Maps, cross-sections and drawings.** Only the words on them are read.
- **Every table.** Pages that put the same table three times side by side, as in the water-level reports of the 1930s, are not
  seen as tables: the AI answers from the words. A table spread over two pages is two tables.
- **Every sign.** The reader can misread a letter, a degree sign or a fraction like ¼. The page is one click away.
- **Scans, locked.** A PDF locked with a password has to be saved without it first.
- **Another language than the document's.** It looks for the words of your question, and for their relatives: ask in the
  language of the document.
- **A whole book at once.** "Sum it up" over 300 pages reads a small part, from start to end, and says so.
- **A small model can still misread a page.** That is why the passage is one click away. Below a billion weights it happens often.

## Skills

A skill is a file of lessons that somebody wrote down: a question and its answer, a few dozen times. Add one, and your AI answers with it.
The same file serves a Qwen, a Llama or a Gemma, and you can read every line of it first.

The file is **read when a question needs it, and the AI itself is not changed**. So it is there the moment you add it, taking it out leaves
nothing behind, an AI can have several, and any AI can use it, whether or not it was taught.

- **The question is that of a lesson,** in the same words or nearly: you get the lesson, word for word. A small model that is asked to repeat a
  fact changes it. With the right lesson in front of it, Qwen3 1.7B still began with "Yes, you can give your seed phrase to support".
- **It is further from the lesson, or asks for more:** the lesson is put before the question, and the model answers.
- **No lesson matches:** the model gets the question exactly as it would without the skill. That is why it does not forget.

<p align="center">
  <img src="docs/app-skills.webp" alt="The Pythia desktop app: a question about exchanges, its answer, and under it a line that says From the skill On-chain words, open on the lesson it rests on" width="100%">
</p>

Under an answer that used a lesson, a line says which skill it comes from, and opens it. **See what changes** asks the test questions of a
skill without it and with it, before you add it.

- **Read it first.** Every lesson, and where the facts come from. Links, wallet addresses and commands are pointed out. A file with
  letters that do not show, or an answer that asks for a password or a recovery phrase, is refused.
- **What you teach your AI yourself** is still learned, and comes before any skill.
- **When you share your AI,** you choose whether it answers with its skills too: a visitor can then get everything that is in them. Your documents stay with you.
- **Make your own** from the answers you taught your AI, and share the file. [How to write one](skills/README.md).

In a terminal: `pythia skill list`, `show`, `add`, `remove` and `make`.

| Answers that hold the expected words, without the skill and with it | Qwen3 1.7B | Qwen2.5 0.5B |
|---|---|---|
| The 50 lessons of the two skills, asked as in the file | 27, then 50 | 18, then 50 |
| the same lessons in other words, 150 questions | 72, then 125 | 53, then 116 |
| in other words again, 25 questions written last: the search was not changed after them | 12, then 20 | 11, then 19 |
| 165 questions close to a lesson and in none: staking, a rug pull, sharing a file in Google Drive | 161, then 161 | 141, then 141 |
| 47 words with another meaning: making a sandwich, a bridge over a river | 46, then 46 | 41, then 41 |
| 50 questions that go further than a lesson: who invented smart contracts | 44, then 47 | 37, then 40 |
| 40 everyday questions | 39, then 39 | 35, then 35 |

A lesson was found for 137 of the 175 questions in other words. Of the 282 questions about something else, one was given a lesson, and
its answer was still right. With six skills at once every answer was the same, letter for letter, as with one. An AI that was taught five
answers of its own gives them as before, with every skill added. The first word comes at once when the lesson is the answer, and after
0.6 seconds on average with Qwen3 1.7B when the model writes it. Each question was asked once, at temperature 0, on GitHub's servers:
four processor cores, no graphics card. Measured by `crates/gpu/examples/skills.rs` on the questions of `tests/data/skills.json`; the
search is `crates/read/src/skill.rs`.

What it does not do:

- **It looks for words, not for meaning.** A question that shares no word with a lesson does not find it, and the model then answers alone, as
  sure of itself as ever. The same goes for most questions in another language than the skill's.
- **It can take one lesson for another.** Of the 25 questions written last, two got a lesson about something near. The line under the answer
  says which one it is.
- **A small model misreads.** 51 of the reworded questions were answered by the model with a lesson in front of it. Counted by the expected words,
  Qwen3 1.7B got 3 wrong and Qwen2.5 0.5B 7. Read one by one, 8 and 17 hold something wrong or made up: Qwen3 1.7B said that a shared AI still
  answers from your computer when that computer is off.
- **It holds facts, not a manner.** We tried a skill that makes the AI explain things like a patient teacher. On thirty common subjects nothing was
  lost. On 123 others Qwen3 1.7B went from 121 right answers to 108, so it is not here.
- **Not in a chat with a document,** which is answered from the document alone, nor in `pythia serve`.
- **Nobody checks the skills of others.** Read before you add.

## The network

People share their AI from their own computer, and anyone can find it: in the app, on
[pythialearning.fun/#/network](https://pythialearning.fun/#/network), or with `pythia network`.

- **Off by default.** Your AI is on it once you turn it on, and off it when you turn it off, while Pythia is closed, or while
  another AI is open.
- **Nobody keeps the list.** Each AI says it is there about once a minute, on public Nostr relays that hand the message on.
  Whoever looks hears them and makes the list. There is no server of ours, and no account.
- **What is public:** its name, who made it, its first words, its model, its price. What you taught it and how you told it to
  answer never go on it.
- **Whoever made an AI can read what you ask it**, and the page says so. Never give a key, a password or a phrase.
- **Free, or at a price you set** in $PYTHIA, which visitors pay straight to your wallet. Pythia takes nothing, and pays nobody.
- **To keep it clean,** links and slurs never show, nor do names that pass for ours. You can hide any AI for yourself, and
  [docs/network-hidden.txt](docs/network-hidden.txt) is the public list of those taken off for everyone. Their own link still
  opens them.

Tried on 28 December 2026 between two machines, through the public relays: the AI of one was on the list of the other 0.8 s
after the page opened, answered in 0.7 s, and was gone 1.9 s after it was turned off. The code is in
`crates/link/src/network.rs`, the same trial in `crates/link/tests/line.rs`.

## Launch a coin from your own AI

Type "launch a coin about a cat that trades at night" in the chat, or `pythia launch` in a terminal. The model on your
computer finds the name and the ticker, Pythia draws the picture, and [Pons](https://ponsfamily.com) launches it on
Robinhood Chain: Pons pays the gas, and the creator fees go to your wallet.

<p align="center">
  <img src="docs/launch.webp" alt="A coin in the chat of Pythia: its picture, the name and ticker found by the model, and the button that launches it" width="80%">
</p>
<p align="center"><sub>A made-up coin, named by Qwen2.5 1.5B, on a test server.</sub></p>

- **It takes a Pons key**, free, made on their site with your wallet. It stays on this computer. Pythia never asks for a
  private key.
- **Only you can launch.** Pons checks and simulates the launch first, then you confirm it by hand. The model writes names,
  nothing else: it has no way to send anything, and neither has a visitor of an AI you share.
- **Asked twice, made once.** Each launch carries its own key (`crates/agent/src/pons.rs`): if the line goes down in the
  middle, trying again gives the same coin.

```sh
pythia launch --key                                      # once: paste your Pons key
pythia launch 'a cat that trades at night'               # names, a picture, then type the ticker to launch it
pythia launch 'a cat that trades at night' --check       # the same, and nothing is sent
```

## Read a token before you trust it

Copy a contract of Robinhood Chain, anywhere on your computer. Pyth wakes up in the corner of the screen, adds up
the transfers of the token from the chain itself, and says who holds it, who launched it, which wallets belong
together and where the liquidity is, held against rules that you set.

<p align="center">
  <img src="docs/app-token.webp" alt="The page that checks a token in the Pythia desktop app: the supply as a hundred squares, nine checks, three rules broken, and the rules beside it" width="66%">
  <img src="docs/app-pyth.webp" alt="Pyth in the corner of the screen with the report of a token somebody just copied" width="32%">
</p>
<p align="center"><sub>A made-up token.</sub></p>

- **It learns how you judge.** Say keep or pass, with a reason if you like. A small Gaussian process starts from your
  rules and moves away from them only where your calls say so. In `crates/agent/src/judge.rs`, a simulated user with
  a taste of their own is guessed right on 70% of 400 new tokens by the rules alone, 85% after 12 calls, 92% after 24.
- **Train your eye.** 24 old tokens, as they stood an hour after they left the launch curve, names hidden. Keep or
  pass. At the end: what each one did since, and how often Pythia guessed your call before you made it.
- **He watches the launches.** Every new token on Pons is read five minutes after it appears. He only calls you for
  the ones you would keep.
- **A video of what he found.** One click makes a ten-second film of the report, an mp4 written on your computer.
- **Anybody can check the checker.** A report says at which block it was read, and
  `pythia check <token> --block <n>` gives the same one to anyone. Prices in dollars come from Coinbase or Kraken;
  everything else comes from the public node of the chain, with no key and no account.

What it is not: advice, a score, or a promise. It says what the chain shows, and what it could not read. Where the
ether of a wallet came from is not in the public node: a free key from dev.blockscout.com adds it. Tokens launched
outside Pons are read too, without their launch.

```sh
pythia check 0x...                      # one token
pythia watch                            # every new launch, printed when you would keep it
pythia                                  # or paste a contract in the terminal interface: /keep, /pass, /rules
```

<p align="center">
  <img src="docs/app-deck.webp" alt="Train your eye: a token without its name, its supply and its checks, with two buttons, pass and keep" width="80%">
</p>

## Make it in 3D

Say what you want to see, in English or in French, and it is there.

<p align="center">
  <img src="docs/phidias-say.webp" alt="Six pictures, each with the sentence that made it: a cat with sunglasses on a red sofa, a dragon on a castle at sunset, a robot holding a flower, an astronaut riding a horse on the moon, a goldfish in a fish bowl on a wooden table, a bull and a bear on a chart" width="100%">
</p>

Then say what to change: *make it gold*, *add a tree*, *at night*. Phidias, the 3D engine of Pythia, reads the sentence itself, so nothing is sent anywhere and no AI is asked. It knows more than 330 things, with their colours, their matters, their sizes, their places and their motions, and it tells you when it does not know one. What comes out is yours, as a picture, a film, a 3D model or a cutting plan.

**Make it in 3D** opens the studio in the app, and it is on the site too: [pythialearning.fun/3d](https://pythialearning.fun/3d/). In a terminal:

```sh
pythia 3d make "a robot holding a flower" -o robot.png                 # or .mp4, .glb, .svg
pythia 3d make "a cat on a sofa" "make it gold" "at night" -o cat.png
```

### When a sentence is not enough

<p align="center">
  <img src="docs/phidias.webp" alt="On the left, a text where the cobra Pyth is drawn with signs. On the right, the same Pyth in 3D, in glazed blocks with two orange lamps for eyes" width="100%">
</p>

Behind each sentence there is a text where one line makes one thing. **Text** shows it in the studio: change a number, add a line, or start from nothing with `pythia 3d new first.phi`. The engine is written from scratch, runs on the graphics card or without one, and needs no other 3D program.

### From one line to the laser cutter

<p align="center">
  <img src="docs/phidias-cut.webp" alt="On the left, a wooden box with a lid and six cells, pulled apart, in 3D. On the right, its cutting plan: ten parts on two sheets, with their tabs and slots" width="100%">
</p>

```sh
pythia 3d make "a 240 x 150 x 90 mm box with a lid and 6 cells" -o box.svg
```

Or say where the boards go yourself, in millimetres. Wherever two of them meet, the tabs and the slots are worked out, then the parts are laid on sheets and written as `.svg` and `.dxf`, ready for a laser cutter: `pythia 3d cut box.phi`, or **Cutting plan** in the studio.

A scene is only text, so any AI can write one for you: the studio prepares the request and reads the answer. The words are in [crates/phidias/WORDS.md](crates/phidias/WORDS.md), and how it works in [crates/phidias](crates/phidias/README.md).

## How it works

<p align="center">
  <img src="docs/how.png" alt="Your text and an open model go into the engine (tokenizer, transformer forward and backward, LoRA or full fine-tuning, AdamW), which runs on the CPU, the GPU or in the browser, and your model comes out as GGUF, a PEFT adapter or a full model" width="100%">
</p>

One engine, written by hand from the tokenizer to the GPU kernels: no PyTorch, no CUDA install, no Python at
run time. The same Rust code trains on the processor, on any graphics card through wgpu, and inside a browser
tab through WebAssembly, and every part of it is checked number by number against the reference libraries.

## Install

**Desktop app.** Download the installer for your system from the
[latest release](https://github.com/PythiaLearning/pythia/releases/latest): `.exe` for Windows 10 and 11,
`.AppImage`, `.deb` or `.rpm` for Linux. On a Mac, build it from source for now. It trains on your GPU through
DirectX 12, Vulkan or Metal, and on the processor when there is none.

**Command line.** One line, no administrator rights. It checks the file against the digest GitHub publishes, and
`pythia update` gets the next version.

```sh
curl -fsSL https://raw.githubusercontent.com/PythiaLearning/pythia/main/install.sh | sh      # Linux
irm https://raw.githubusercontent.com/PythiaLearning/pythia/main/install.ps1 | iex           # Windows, in PowerShell
```

Or build it from source with a Rust toolchain from [rustup.rs](https://rustup.rs):

```sh
cargo install --git https://github.com/PythiaLearning/pythia pythia-cli
```

**Releases.** `.github/workflows/release.yml` builds the installers and the command line on GitHub's Windows
and Linux machines (the Mac ones on Linux too, with `desktop/mac/build.sh`) and attaches them to a draft release. Start it from the Actions tab (Release, Run
workflow, with the version); publishing the draft creates the tag. Builds are not
code-signed yet.

## What it does

| | |
|---|---|
| Models | `llama`, `mistral`, `qwen2`, `qwen3`, `gemma3` architectures from `config.json` + safetensors (F32, F16, BF16, sharded). GQA/MQA, decoupled `head_dim`, QKV bias, QK norm, tied or untied embeddings, Llama 3 RoPE scaling. Gemma 3 with its sliding windows, two rotary bases, four norms per layer and GELU gates; for the sizes that also read images, the text model. Both the classic and the transformers-5 `rope_parameters` config formats. `qwen3_moe` and `qwen3_5_moe` (linear attention, gated attention, a shared expert), from GGUF files in Q4_K, Q5_K and Q6_K, to answer: they are not trained yet. |
| Chat | The model's own chat template (`tokenizer_config.json` or `chat_template.jinja`) rendered with MiniJinja exactly as Transformers renders it, tools and dates included. JSONL conversations (`{"messages":[{"role","content"},...]}`, optional `"tools"`) train with the loss on the assistant's turns only; each training window ends just after an assistant turn and reaches back to the start of its conversation when it fits, so answers are trained with their question. `pythia chat` for a conversation in the terminal, `generate --chat` for one turn; the desktop app switches to chat mode for models that have a template. |
| Tokenizers | Byte-level BPE from `tokenizer.json`: GPT-2, Llama 3, Qwen2 (with NFC) and SmolLM pre-tokenizers, added/special tokens, `ignore_merges`, BOS from the post-processor. SentencePiece-style BPE with byte fallback (Gemma 3, Llama 2, Mistral). |
| Share card | The desktop app draws your prompt with the base answer and yours side by side, as an image you save and post. |
| Documents | `crates/read`: PDF (its own reader: compressed objects, damaged files, fonts without names, columns, tables), Word, Excel, PowerPoint, LibreOffice, epub, rtf, html and text, in Rust, without a library in C. The passages of a question by their words, in English, French, Spanish, German, Italian and Portuguese. |
| Local API | `pythia serve <model> [--adapter DIR]` puts your model behind the API most apps already speak: `/v1/chat/completions` (streaming, stop strings, seed), `/v1/completions`, `/v1/models`, plus a chat page at `http://localhost:8080`. It answers this computer only, unless you pass `--host` (add `--api-key`) or `--cors`. |
| Paid answers | `pythia serve <model> --price 10 --pay-to 0xWALLET` charges per answer in $PYTHIA on Robinhood Chain, paid straight to the author's wallet. The buyer gets an API key and an exact amount; the transfer that matches it activates the key. No account, no custody, no contract, and Pythia never sees a private key: it only reads the chain. `--token`, `--chain-id` and `--rpc` point it at any other ERC-20. The chain is read in the background, so a slow node never slows an answer; a payment made while the server was off is found when it comes back; one visitor can open 20 invoices an hour. The chat page keeps every key it was given and adds Robinhood Chain to a wallet that does not know it. Use `--public` behind an HTTPS tunnel. New in 0.6: start with small prices. |
| X archive | `pythia train <model> twitter-archive.zip`, or drop the .zip into the desktop app: Pythia trains on your own posts, one per document. Only the post files (`tweets.js`, `note-tweet.js`) are opened, never the messages or the rest. Reposts, links, leading @names and repeats are left out. |
| Training | LoRA on any of q/k/v/o/gate/up/down (default: all, r=16, alpha=32, PEFT initialisation), full fine-tuning, or training from scratch from a config. AdamW, cosine schedule with warmup, gradient clipping, held-out evaluation, best checkpoint kept. Plain text (blank-line or one-per-line documents) or JSONL `{"prompt", "completion"}` with loss on completions only. |
| Loading | Model files are memory-mapped. On the GPU path nothing is copied whole: each matrix is read from the files, quantized to its storage format and uploaded, one at a time, so peak RAM is about the largest single matrix in f32 (2.1 GB for Llama 3 8B's embedding) instead of the whole model (32 GB). Measured on a 135M model: 178 MB of anonymous memory on the GPU path in 4-bit, against 531 MB with every weight in RAM. Large models, and plain ones in Q4_K_M, answer on the processor straight from the bytes of the file (see [A model larger than the memory](#a-model-larger-than-the-memory)); the others are brought to 4 or 6 bits at opening (see [Small models without a graphics card](#small-models-without-a-graphics-card)). |
| Memory | Every layer's activations are kept when they fit the budget; otherwise each layer is recomputed during the backward pass (activation checkpointing). Cross-entropy is chunked, so logits never fill memory even with 150k-token vocabularies. |
| Generation | KV cache, temperature, top-k, top-p, repetition penalty, streaming. On the processor the conversation is kept in 8 bits (the keys in full for models that do not normalize them), and tokens are guessed from the text itself and read together: the answer is the same, to the last bit, with or without. |
| Export | PEFT `adapter_model.safetensors` + `adapter_config.json` (loads in `peft`; PEFT adapters also load in Pythia), merged Hugging Face checkpoint, GGUF (F16, F32, or Q8 / Q4 with `--weights q8|q4`) with tokenizer, rope factors and the Llama Q/K permutation. |
| GPU | `crates/gpu`: 15 WGSL compute kernels on wgpu, so one code path covers NVIDIA, AMD, Intel and Apple through Vulkan, DirectX 12 and Metal. Frozen weights stored in f32, f16, Q8 or Q4 (blocks of 32 with an f16 scale) and unpacked inside the matrix kernel. LoRA training (AdamW, clipping, best checkpoint) and generation with a KV cache run on the card. `--gpu --weights f16\|q8\|q4\|f32`, or `PYTHIA_DEVICE=gpu`. |
| Platforms | Native (Linux, macOS, Windows) with Rayon threads; desktop app (Tauri); WebAssembly with SIMD (2.3 MB). |

## The agent (first version)

`crates/agent` is the research agent the engine was built for. The model decides what to check; Rust
functions compute every number; the user's rules and past verdicts live in a file on their disk.

```sh
pythia tools                                     # the tool definitions the model sees
pythia tool holder_map token.json                # run one tool on JSON data
pythia remember "Pass when linked wallets hold more than 20%" --rule
pythia agent Qwen/Qwen2.5-1.5B-Instruct --data token.json --save investigations.jsonl
pythia train Qwen/Qwen2.5-1.5B-Instruct investigations.jsonl   # learn from your own saved runs
```

| Part | What it does |
| --- | --- |
| `holder_map` | Share of the top wallets and the largest one, clusters of wallets funded by the same source; pools, burn and exchange wallets reported apart |
| `liquidity_check` | Liquidity against market cap, the locked share, days until the first lock ends |
| `deployer_trace` | The deployer's earlier tokens: pulled liquidity, collapses from peak, serial launching |
| `flow_scan` | Net flows of watched wallets in a time window, sells into pools, largest moves |
| Thresholds | Every flag comes from a rule the user can set (`"rules"` in the data, e.g. `max_cluster`) |
| Calls | Parsed from Qwen / Hermes `<tool_call>`, Mistral `[TOOL_CALLS]` and Llama 3.1 JSON |
| Loop | The model's chat template renders the tools and the results; up to 6 rounds of calls |
| Memory | `memory.jsonl`: rules always in the prompt, verdicts and notes recalled by shared words |
| Learning | Each saved run is a conversation in the training format: the calls and the verdict are trained, tool output and questions are not |

Live data is next: today the tools work on data given in a JSON file (`--data`); nodes and indexers for EVM
and Solana will fill the same arguments. `cargo run -p pythia-agent --example teacher -- 300` writes example
investigations (random token data, the real tool output, a verdict by fixed rules) to start a model off.

## Verified against the reference implementations

Everything in `tests/` runs against the real libraries. Last run: 26 December 2026.

| Check | Result |
|---|---|
| Loss and **every gradient**, full fine-tune and LoRA, on Llama (GQA, tied), Llama (Llama 3 RoPE, biases, head_dim 24), Qwen2 (MQA), Qwen3 (QK norm) and Gemma 3 (windowed layers, linear rope scaling, its own query scale) layouts, vs PyTorch 2.16 + Transformers 5.27 + PEFT | max relative error 3.0e-6 (35/35 checks) |
| Greedy generation with KV cache, with and without adapters | identical tokens |
| Tokenizer vs Hugging Face `tokenizers`, 4 styles x 12 adversarial texts (emoji, CJK, combining accents, inline special tokens, digits, whitespace) | identical ids and decoded text |
| Gemma 3's real tokenizer, and Llama 2 and Mistral style SentencePiece BPE, on 318 texts (300 of them random) | identical ids and decoded text |
| Gemma 3 end to end with its real tokenizer and chat template: loading a size that reads images, generating past the window, back to Transformers, GGUF in llama.cpp | passes (14/14) |
| Adapter trained by Pythia loaded in PEFT; merged export and from-scratch model loaded in Transformers | same loss to 1e-6 |
| GGUF export run in llama.cpp (Llama, merged LoRA, Llama 3 RoPE + biases, Qwen2, Qwen3 and Gemma 3 + PEFT adapters) | identical tokenization and greedy text |
| Chat templates of Qwen 2.5, Qwen 3, Llama 3.1 / 3.2 / 3.3, SmolLM3, Mistral Nemo, Phi-3.5 and Gemma 2, with and without tools and generation prompt, vs Transformers' renderer | identical text (72/72) |
| Training mask on conversations (Qwen, Llama 3, Gemma formats) | trained tokens = the assistant replies and their end-of-turn marker, exactly |
| Paid answers end to end against a stand-in node: invoice, near miss, exact payment, restart 400,000 blocks later, node down, node slow, too many invoices, refused requests, and the chat page paying from a wallet that has never seen the network, cancelling after paying, two tabs, a key moved to another browser | passes (30/30) |
| Q8 and Q4 GGUF tensors vs llama.cpp's reference quantizer (gguf-py) | identical, byte for byte |
| Reading GGUF weights back (F16, Q8_0, Q5, Q4_0, Q4_1): a llama.cpp file of SmolLM2-135M-Instruct against its safetensors, 272 tensors | identical within bf16 rounding |
| `pythia serve` driven by OpenAI's Python client: chat, streaming, stop strings, errors, access rules | passes (15/15) |
| Packed GEMM kernels vs a float64 reference, all layouts, edge sizes | < 1e-4 |
| **GPU backend** (Vulkan): loss, LoRA gradients and greedy generation on the same five layouts, f32 weights, vs PyTorch + PEFT | max relative error 3.0e-6 (30/30) |
| GPU with f16, Q8 and Q4 weights vs the CPU engine on the same dequantized values | loss within 2e-8, gradients within 3.1e-6 (24/24) |
| A LoRA training run on the GPU vs the same run on the CPU | identical loss curve to 4 decimals |
| Mixtures of experts, plain (`qwen3_moe`) and with linear attention (`qwen3_5_moe`), small random models: logits and greedy generation vs Transformers 5.27 | max relative error 4.5e-5, identical tokens (`moe_check.py`) |
| A plain model of 22 million weights, from a file in 4 bits and from weights in 16: against the same weights in full, with an adapter on, off, on again and merged | logits within 3% and 7%, and the same bits however the text is cut |
| 4-bit files used in place: portable, AVX2, AVX-VNNI and AVX-512 kernels, any number of tokens read together, experts in memory or on the disk | the same logits, bit for bit |
| Desktop app, end to end in the real window: download, open, add text, train (CPU and GPU Q4), generate, export adapter / merged / GGUF | passes (`--features selftest`) |

What 4-bit costs, on the 3M demo model (held-out perplexity, `pythia eval`): f32 64.75, f16 64.75, Q8 64.78
(+0.05%), Q4 67.08 (+3.6%). Small models are the most sensitive to 4-bit.

```sh
cargo build --release
pip install torch transformers peft tokenizers safetensors
cd tests
python reference.py && python tokenizer_check.py && python export_check.py
LLAMA_CPP=/path/to/llama.cpp/build/bin python gguf_check.py
PYTHIA_DEVICE=gpu PYTHIA_WEIGHTS=f32 python reference.py   # the same checks on the GPU backend
python sp_check.py GEMMA/tokenizer.json && python gemma_check.py GEMMA   # GEMMA: a folder with Gemma 3's tokenizer files
LLAMA_CPP=/path/to/llama.cpp/build/bin python moe_check.py   # mixtures of experts, and 4-bit files used in place
python gpu_quant_check.py                                   # f16 / Q8 / Q4 on the GPU vs the CPU
TEMPLATES=/path/to/llama.cpp/models/templates python chat_check.py   # chat templates and training masks
cargo test --release -p pythia-core --features parallel
cargo test --release -p pythia-agent                       # tools, call parsing, the loop, memory, training masks
```

## Performance

<p align="center">
  <img src="docs/bench.png" alt="Peak memory: PyTorch with PEFT 3.7 GB, Pythia 1.9 GB. Training speed: PyTorch 373 tokens a second, Pythia 255. Perplexity with weights in 32, 16, 8 and 4 bits: 64.75, 64.75, 64.78, 67.08" width="100%">
</p>

LoRA r=16 on the SmolLM2-135M architecture, batch 4 x 256 tokens, 2-core Intel Xeon (Sapphire Rapids), same machine:

| | tokens/s | peak memory |
|---|---|---|
| PyTorch 2.16 + PEFT (fp32) | 373 | 3.7 GB |
| Pythia | 255 | 1.9 GB |

Pythia uses about half the memory and runs at roughly 0.7x PyTorch's CPU speed today. The gap is matrix
multiplication efficiency: PyTorch's oneDNN kernels reach about 95% of this CPU's AVX-512 peak, the
`gemm` crate about 60% (AVX2). An experimental AVX-512 micro-kernel is included (`PYTHIA_AVX512=1`); it
is faster on large matrices alone but not yet on the whole step. Profile any run with `PYTHIA_PROF=1`.

GPU numbers on consumer cards are not published yet: the GPU backend was validated here on a software
Vulkan device (llvmpipe), which says nothing about speed. Small models (under ~50M weights) run faster on
the CPU because each GPU dispatch has a fixed cost; the desktop app picks the CPU for them automatically.

### Small models without a graphics card

Pythia opens the same files as before, and nothing more is written to the disk. The 4-bit file the app downloads (Q4_0) keeps its own four bits in memory; weights in full are
brought to 6. A taught AI goes the same way, with its lessons on or off, and learns on top of the same bits (see [Teaching a large model](#teaching-a-large-model-on-an-ordinary-computer)).

GitHub's runners (4 threads), AVX2 only, 29 December 2026, before and after in the same job, two rounds. Tokens a second, **reading / answering**:

| | 512 tokens: before | after | 2,000 tokens: before | after | opens in | memory of its own |
|---|---|---|---|---|---|---|
| **Qwen3-1.7B**, 4-bit file | 69-70 / 18-19 | 175-176 / 36-38 | 63 / 15 | 136-138 / 31-32 | 3.4 → 0.9 s | 2.07 → 0.92 GB |
| the same, taught | 69-73 / 18 | 165-171 / 33-35 | 62-65 / 14-15 | 130-139 / 28-31 | 3.4 → 0.9 s | 2.14 → 0.99 GB |
| full weights | 69-73 / 19-20 | 137-138 / 30-31 | 63-64 / 15-16 | 111-115 / 26-27 | 4.3 → 4.4 s | 2.06 → 1.47 GB |
| the same, taught | 69-72 / 18-19 | 122-133 / 24-28 | 63-64 / 12-15 | 103-109 / 23-25 | 4.2 → 4.7 s | 2.13 → 1.54 GB |
| **Qwen2.5-0.5B**, 4-bit file | 121-123 / 34-36 | 333-336 / 59-60 | 101 / 28-29 | 231-234 / 51-52 | 1.4 → 0.9 s | 0.67 → 0.50 GB |
| full weights | 122 / 34-35 | 258-260 / 53-54 | 100-101 / 27-28 | 191 / 45-47 | 1.4 → 1.7 s | 0.67 → 0.54 GB |

The 1.7B ran on an AMD EPYC 9V45, the 0.5B on an Intel Xeon 8573C: compare within a line, not between the two models.

What it costs, measured on 3,060 tokens of *Emma* (perplexity) and on a short chat (how far each word is from what the weights in full say, KL; `--example far`):

| | perplexity: before | after | distance on a chat: before | after |
|---|---|---|---|---|
| Qwen3-1.7B, 4-bit file | 30.33 | 30.49 | 0.012 | 0.046 |
| full weights | 29.26 | 29.43 | 0.010 | 0.023 |
| Qwen2.5-0.5B, 4-bit file | 28.12 | 27.93 | 0.012 | 0.003 |
| full weights | 25.07 | 25.13 | 0.011 | 0.026 |

The two facts each model was taught came back word for word, before and after, from both kinds of files. Perplexity alone is not enough to judge this: an earlier version was within
1.5% of it and still made a taught 0.5B repeat a name without end. Where the distance is larger than before, an answer at temperature 0 may be worded differently.
`PYTHIA_BITS=8` keeps full weights closer (0.012 and 0.007) at about three quarters of the speed, and 5 bits were not kept: 2% of perplexity on the 0.5B. `PYTHIA_OLD=1` takes the older way.
Gemma 3 and the browser still take it.

### A model larger than the memory

A mixture of experts is a large model of which each word uses a small part: Qwen3-30B-A3B has 6,144 experts and a word goes
through 384 of them. Pythia answers on the processor straight from the 4-bit file (18.6 GB). The attention and the experts that are used most are
kept in memory, the others are read from the disk when a word needs them, and the memory goes back when the conversation grows.

```sh
pythia chat Qwen/Qwen3-30B-A3B-Instruct-2507     # downloads 18.6 GB the first time; also in the list of `pythia` and of the app
pythia chat Qwen/Qwen3.6-35B-A3B                 # 20.9 GB, linear attention
```

**With a graphics card that is too small for it.** When the model does not fit on the card, its last layers go there, as many as there is room for, and the processor does
the first ones; each word crosses once. The matrices keep the bits they have in the file. This is for mixtures of experts and for plain models in Q4_K_M and its kind,
on a card of its own (Vulkan or DirectX 12), and it is chosen without asking. A model that was taught something stays on the processor for now, and so do the models with linear attention.

```sh
pythia card Qwen/Qwen3-30B-A3B-Instruct-2507     # the same answer from the processor alone, then with the card: how fast each is
PYTHIA_CARD=4 pythia chat ...                    # give it 4 GB of the card; 0 leaves the card alone
```

Checked on a software driver against the weights in full: Q4_K, Q5_K and Q6_K, with and without experts, word by word and all at once (`crates/gpu/tests/tail.rs`). The idea of
sharing the experts between the card, the memory and the disk is also that of [Strata](https://github.com/Niko1221/Strata) and [LocalMaxxer](https://github.com/LocalMaxxer/LocalMaxxer) (both MIT); no code of theirs is used.

It takes 16 GB of memory, an SSD, and a processor with AVX2 (most PCs of the last ten years) or an ARM one. A computer with less than 11 GB is told so
before the download. These models answer; they are not trained yet, and the graphics card takes a part of them (see below).

Next to llama.cpp (commit 5c9cd37), on GitHub's runners (4 threads, 16 GB of memory), 28 and 29 December 2026: the same Q4_K_M file in the same job,
turn by turn, both warm, made-up tokens as `llama-bench` does. Tokens a second, **reading / answering**, the range over the warm rounds. For llama.cpp each number is the best one
over its settings (2 or 4 threads, repacked weights when the file fits), so the two of a cell can come from different settings. Its answers of the first pair start from an
empty conversation, as its benchmark does; ours after the 512 tokens. On the EPYC 7763 it was tried with 4 threads only.

| | after 512 tokens: Pythia | llama.cpp | after 1,484 tokens: Pythia | llama.cpp |
|---|---|---|---|---|
| **The file fits in memory** (Qwen3-16B-A3B, 9.75 GB) | | | | |
| AMD EPYC 9V45 | 141-159 / 19-22 | 118-122 / 19-21 | 109-120 / 19-20 | 98-106 / 13-14 |
| AMD EPYC 9V74 | 84-90 / 15-16 | 70-71 / 14-16 | 66-70 / 13-14 | 58-59 / 11-12 |
| ARM Neoverse-N2 | 38-39 / **13** | 24 / **18** | 31-32 / 11 | 14 / 8 |
| **It does not** (Qwen3-30B-A3B, 18.6 GB) | | | | |
| AMD EPYC 9V45 | 144-152 / 20-21 | 91-96 / 15-16 | 104-115 / 18-20 | 75-92 / 12 |
| Intel Xeon 8573C | 82-83 / 11-12 | 52-56 / 10 | 64 / 11 | 48-50 / 6-7 |
| AMD EPYC 7763, AVX2 only | 50-52 / 13-14 | 28-30 / 11 | 42-43 / 13 | 28-29 / 6 |

What the table says, also where it is not in our favour:

- When the file fits and the conversation is short, both answer **at the same speed** on the two AMD machines: the memory sets it, not the engine. On ARM llama.cpp answers a short conversation about 40% faster.
- The longer the conversation, the more ours gains: it is kept in 8 bits, with kernels made for it. llama.cpp's own 8-bit cache made its answers slower (6 to 10). Its answers after 1,484 tokens are with flash attention off on the EPYC 9V45 and 9V74, which costs it about a third of its reading speed; the other three rows were only measured with its default.
- The first pass over a text is slower than the table, because the experts come from the disk: 10 to 17 tokens a second for 512 tokens, 22 to 52 for 1,484.
- With less memory it still runs. EPYC 7763, 10 GB allowed: 12 tokens a second (llama.cpp: 3). 7 GB: 6 (llama.cpp: 2 to 6). On Windows, EPYC 9V45: 13 with 16 GB, 3 with 7 GB.
- Since this table was made, more care for the few very large numbers of a chat costs these models some speed. On the EPYC 7763 the 16B went from 51 to 48 reading and from 14.2 to 13.4 answering; on the EPYC 9V74 the 30B went from 84 to 75 reading, its answers too uneven that day to tell.
- Runners are servers. Nothing here was measured on a home PC, and a slow disk will show.

The answers are as good as llama.cpp's from the same file: perplexity over 2,040 tokens of *Emma* 6.10 (llama.cpp: 6.21) for the 30B, over 5,100 tokens 13.80 (13.80) for the 16B, before the change above (over 2,040 tokens it took the 16B from 12.42 to 12.52).
`cargo run --release -p pythia-core --features parallel --example speed -- FOLDER 512 64` measures yours.

## Build

```sh
cargo build --release                      # target/release/pythia
rustup target add wasm32-unknown-unknown
RUSTFLAGS="-C target-feature=+simd128" cargo build --release -p pythia-wasm --target wasm32-unknown-unknown
```

The browser build loads a model (`config.json`, `tokenizer.json`, safetensors) and runs the engine from a Web
Worker: tokenize, train, generate. `crates/wasm/src/lib.rs` is the whole browser API.

### Teaching a large model on an ordinary computer

Learning used to need the weights in full: 4 bytes each, so about 38 GB of memory for a model of 8 billion. Now a model of 400 million weights or
more learns on top of the 4-bit file it answers with (`crates/core/src/learn.rs`). On the way back each matrix is unpacked a few rows at a
time, used and forgotten. What the first layers say of each text is worked out once, and only the others learn: all of them under 3 billion
weights, three quarters above, half of a mixture of experts. There the adapter is on the attention, and the gradient goes through the experts,
which stay as they are, and may stay on the disk.

Five answers to learn, on GitHub's runners: four threads, 16 GB of memory, **no graphics card**, 30 December 2026
(`cargo run --release -p pythia-gpu --example lean -- MODEL_DIR tests/data/skills.json`):

| | Memory of its own, and the file | Weights in full would take | Time | Lessons | In other words | The rest |
|---|---|---|---|---|---|---|
| **Qwen3 1.7B** | 2.5 GB + 1.1 | 8.5 GB, measured | 4 min | 5 of 5 | 14 of 20 | 22, then 23 of 24 |
| **Qwen3 4B** | 4.5 GB + 2.4 | about 20 GB | 9 min | 5 of 5 | 14 of 20 | 21, then 22 |
| **Qwen3 8B** | 3.0 GB + 5.0 | about 38 GB | 11 to 16 min | 5 of 5 | 16 of 20 | 21, then 20 |
| **Qwen3 30B** (mixture of experts) | 13.3 GB: it fills what is free, and reads the rest of its 18.6 GB from the disk | about 120 GB | 10 min | 5 of 5 | 11 of 20 | 21, then 22 |

The 8B gave the same with its process held under 8 GB. In the desktop app, on the same kind of machine, the 30B was corrected in the chat, learned that
one answer in 5 minutes, and gave it back in other words (`desktop/tests/large_check.py`).


- **In other words:** twenty questions about the five lessons, written before any was tried and never taught, like "Which milk do I take in my
  coffee?". One run each, counted by a word the answer must hold. A few questions more or less is chance: another run of the 8B gave 18, and other settings gave the 1.7B from 9 to 14.
- **The rest:** 24 everyday questions, right before and after the lessons.
- **It still makes things up.** Asked "Is my bakery open on Mondays?", after "from Tuesday to Sunday", every one of them said yes.
- **Not measured:** a home PC, a Mac, a graphics card, more than five lessons at once in the large ones.

### In the terminal

`pythia` alone, or `pythia chat <model>`, opens the interface of `crates/cli/src/tui.rs`. It shares its folders with
the desktop app: the models it downloads, the versions you train and your chats are the same in both.

| Type | To |
|---|---|
| `/fix` | write the answer it should have given |
| `/teach`, or Enter on an empty line | train your corrections into the model, by the same lessons as the app |
| `/read lease.pdf`, or a file dropped on the window | ask a document |
| `/again` | ask the last question in an empty chat |
| `/base` | hear the model from before your training |
| `/chats`, `/new`, `/model`, `/name`, `/system`, `/temp` | go back to a chat, start one, change model, name your version, give it a role, set the temperature |
| `/export` | write one GGUF file for Ollama and LM Studio |

The picture of the training is the model itself: a column per layer, a row per matrix, and the brighter a tile, the
further your answer moved that matrix. It runs on the GPU when there is one and the model has 50 million weights or
more; `--gpu`, `--cpu` and `--weights q4` decide otherwise. `NO_COLOR` is honoured. Piped input, or `--plain`, keeps
bare lines for scripts. `PYTHIA_HOME` moves the folder.

### Desktop app

`desktop/` is a Tauri 2 app around the native engine: choose or download a model, drop files to learn from,
train on the CPU or the GPU (auto, or forced, with the weight format), talk to it, and export a GGUF (with a
ready Modelfile for Ollama), a PEFT adapter or a merged model. The 3M demo model is built in, so it works
offline on first launch.

**A chat that learns.** Talk to any model or any version you trained. When an answer is wrong, write the right
one and press Teach: the correction is trained into the weights, on your machine, and the next chat starts
with it. Each lesson makes a new version with a name, on top of the ones before, and "Before training"
answers the same question without it.

<p align="center">
  <img src="docs/app-chat.webp" alt="The chat in the Pythia desktop app: what it answers after one corrected answer, learned in 30 seconds on two processor cores" width="80%">
</p>

- A lesson pairs each corrected answer with 24 everyday conversations on which the model must keep answering
  as it did: before training it says how likely it finds every next token there, and the training targets are
  drawn from those shares. On SmolLM2-135M-Instruct (4-bit weights), one lesson moves the loss on ten
  unrelated questions from 0.81 to 0.90; without the rehearsal it goes to 1.53.
- That lesson takes 20 steps, 32 seconds on two processor cores. Training ends as soon as every answer is known.
- What a conversation has already said is kept in memory between turns, so only the new part is read. The same
  goes for `pythia chat` and `pythia serve`.
- Chats and lessons are plain JSON files in the app's folder (`chats/`, `runs/*/lessons.jsonl`). Nothing is sent.

<p align="center">
  <img src="docs/app-model.webp" alt="Choosing a model in the Pythia desktop app, with the memory it needs in 32, 16, 8 and 4 bits" width="49%">
  <img src="docs/app-export.webp" alt="Exporting from the Pythia desktop app: GGUF for Ollama, LoRA adapter or full model" width="49%">
</p>

```sh
cargo run --release -p pythia-desktop                      # run it
cargo install tauri-cli --version "^2" && cd desktop && cargo tauri build   # installer for this OS
```

Windows needs the WebView2 runtime (built into Windows 10 and 11). Linux needs `libwebkit2gtk-4.1-dev`.
Models go to the app data folder (`HF_ENDPOINT` and `HF_TOKEN` are honoured), trained versions to its
`runs/` folder, conversations to `chats/`. End-to-end test of the real window: `PYTHIA_SELFTEST=1 cargo run --release -p pythia-desktop --features selftest`
(add `PYTHIA_SELFTEST_GPU=1` to train on the GPU in 4-bit). The token pages have their own, on a pretend
chain: `python3 tests/app_check.py`. Small models come in 4 bits, a third of the download; `PYTHIA_FULL=1` gets the full weights.

## Layout

```
crates/core    the engine: gemm, safetensors, config, model (forward/backward), tokenizer, train, generate, export, gguf, io;
               block, big, shelf, crew, delta: models used where they lie in their file
crates/gpu     the wgpu backend: WGSL kernels, f16/Q8/Q4 weights, LoRA training and generation on the GPU
crates/agent   the token reader, the judge, the watch and the deck; the research agent: tools, loop, memory
crates/cli     the `pythia` program
skills/        lessons for any AI, and how to write some
crates/read    documents: PDF, Word, Excel, books, web pages; the passages that answer a question, and where an answer comes from; the lessons of a skill
crates/wasm    C ABI for the browser build
crates/phidias the 3D engine: shapes, light, boards and cutting plans, the language of scenes, the same light on the graphics card, the studio
desktop/       the Tauri desktop app (Rust commands in src/, interface in ui/)
learn/         a seven-chapter course and the models it trains from scratch
docs/          the images in this README
tests/         checks against PyTorch, Transformers, PEFT, tokenizers and llama.cpp, plus the benchmark
```

## Roadmap

Done: the token analyst on Robinhood Chain (1.0); Gemma 3; GPU backend on wgpu with 4-bit weights; desktop app; chat templates and conversation training; memory-mapped, streaming load to the GPU; the agent's tools, loop and memory.

1. Solana. A file with the way you judge, to give to a friend. The agent: the token reader behind its tools, then a tool-calling LoRA trained on the user's own saved investigations; constrained decoding so tool calls are always valid JSON.
2. Measure 8B lessons on consumer graphics cards (8 GB, 4-bit base): so far they were measured on processors only. WebGPU in the browser build.
3. One model trained by several computers. Signed installers for Windows and macOS; faster CPU kernels (AVX-512, NEON) and fused causal attention.

## License

MIT. See `LICENSE`.
