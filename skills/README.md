# Skills

A skill is a file of lessons: questions and their answers. It holds no weights and no program. It is kept beside your AI, which reads
the lesson a question needs and answers with it. Nothing is trained, so the same file serves a Qwen, a Llama or a Gemma, and you can
read all of it first.

- In the app: **Skills**, then look inside one, or open a file, or paste its link on GitHub.
- In a terminal: `pythia skill list`, `pythia skill show on-chain-words`, `pythia skill add <AI> on-chain-words`.

## Make one

Correct your AI a few times, then press **Make one** and choose which of those answers go in the file. `pythia skill make`
does the same. The file is plain JSON, and it can be written by hand:

```json
{
  "pythia": "skill",
  "version": 1,
  "name": "Tea at Marlow",
  "by": "Ada",
  "about": "What we serve, and who pours it.",
  "kind": "facts",
  "price": null,
  "sources": ["The menu of the bakery"],
  "lessons": [
    { "q": "Which tea do you serve at Marlow?", "a": "Marlow serves smoked black tea from Yunnan.", "also": ["What tea can I drink at Marlow?"] }
  ],
  "tests": [
    { "q": "I would like some tea at Marlow. What is there?", "a": "Marlow serves smoked black tea from Yunnan.", "has": ["Yunnan"] }
  ]
}
```

| | |
|---|---|
| `lessons` | 1 to 40. A question (400 letters at most) and its answer (1,200 at most) |
| `also` | up to 4 other ways to ask the same thing |
| `tests` | up to 12 questions that are not lessons. **See what changes** asks them without the skill and with it |
| `has` | what a right answer holds, `"blue|white"` for one or the other. Without it, the answers are shown and not counted |
| `sources` | where the facts come from |
| `kind` | `"facts"`, which is also what a file without it holds. There is no other kind today |
| `price` | kept for later. Only free skills can be added today |

## How a lesson is found, and how to write one that is

The words of the question are compared with those of each lesson. The rarer a word is in the skill, the more it counts. No other model is
involved, so:

- **Write the ways people really ask,** in `also`. A question that shares no word with a lesson never finds it.
- **Name the subject in the question.** "What is a bridge in crypto?" and not "What is a bridge?": a question about a river then stays
  out of it. When nearly half of the lessons name the same thing, like Pythia in its handbook, a question that names it is taken for one
  about the skill.
- **Write the answer as it should be read.** When the question is the one of the lesson, the answer is shown word for word. One or two
  short sentences, with the subject in them: "A gwei is one billionth of an ether", not "It is one billionth of an ether". Do not begin
  with yes or no: "Pythia is free, with no account" answers both "Is it free?" and "Do I need an account?".
- **One fact for each lesson.** Up to three lessons are given to the model when a question is near several.

Lessons may look alike: 25 chess openings, which a model that was trained on them mixed up, each came back right.

## What is refused, and what is said aloud

A file is refused when it holds letters that do not show, marks that a model takes for the end of an answer, or an answer that
asks for a recovery phrase, a private key, a password or a card number. Links, wallet addresses, names of coins, commands to run
and anything about keys are allowed, and shown before the first lesson. The rest is for you to read: nobody checks the
skills of other people.

## The ones here

`index.json` is the list that Pythia shows. The app comes with a copy of these files, for a computer without a connection, and
reads the latest ones here when it can. A new one is welcome as a pull request, with its sources.
