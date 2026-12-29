# Skills

A skill is a file of lessons. It holds no weights and no program: when you add one, the AI on your computer learns the
lessons there. So the same file serves a Qwen, a Llama or a Gemma, and you can read all of it first.

- In the app: **Skills**, then look inside one, or open a file, or paste its link on GitHub.
- In a terminal: `pythia skill list`, `pythia skill show patient-teacher`, `pythia skill add <AI> patient-teacher`.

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
  "price": null,
  "sources": ["The menu of the bakery"],
  "lessons": [
    { "q": "Which tea do you serve?", "a": "Smoked black tea from Yunnan.", "also": ["What tea can I drink here?"] }
  ],
  "tests": [
    { "q": "I would like some tea. What is there?", "a": "Smoked black tea from Yunnan.", "has": ["Yunnan"] }
  ]
}
```

| | |
|---|---|
| `lessons` | 1 to 40. A question (400 letters at most) and the answer to learn (1,200 at most) |
| `also` | up to 4 other ways to ask the same thing. They matter: with two of them, a small model answers far more questions that are worded in yet another way |
| `tests` | up to 12 questions that are never learned. They are asked before and after, to show what the skill changed |
| `has` | what a right answer holds, `"blue|white"` for one or the other. Without it, the answers are shown and not counted |
| `sources` | where the facts come from |
| `price` | kept for later. Only free skills can be added today |

What teaches well: one fact for each answer, one or two short sentences, the subject named in the answer ("A gwei is one
billionth of an ether", not "It is one billionth of an ether"), and lessons that do not look too much like each other. We tried 25 chess
openings: they are so alike that Qwen3 1.7B gave the moves of one for another. We also tried 25 false friends between French and
English: asked in other words, Qwen2.5 0.5B did no better than before. Neither is here.

## What is refused, and what is said aloud

A file is refused when it holds letters that do not show, marks that a model takes for the end of an answer, or an answer that
asks for a recovery phrase, a private key, a password or a card number. Links, wallet addresses, names of coins, commands to run
and anything about keys are allowed, and shown before the first lesson. The rest is for you to read: nobody checks the
skills of other people.

## The ones here

`index.json` is the list that Pythia shows. The app comes with a copy of these files, for a computer without a connection, and
reads the latest ones here when it can. A new one is welcome as a pull request, with its sources.
