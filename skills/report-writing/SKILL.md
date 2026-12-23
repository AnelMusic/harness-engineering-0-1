---
name: report-writing
description: The house format for written reports such as REPORT.md, summaries and findings documents. Use it before you write any document that a human will read.
---

# Report writing

A reader opens a report to learn one thing, whether the work succeeded. Answer that first and let the rest be evidence. Most readers stop after the first two lines, so those lines must carry the whole message.

## The format

Use exactly these four sections in this order. Do not add a title above them, do not add other sections and do not rename them.

```markdown
## Result
## What changed
## Evidence
## Open points
```

### Result

One or two sentences. What was done and whether it worked.

- Lead with the outcome. "slugify.py turns titles into URL slugs and all 5 tests pass." The reader knows the answer after one line.
- If the work only partly succeeded, say so in the first sentence. "The parser handles CSV files, JSON support is still missing."
- If it failed, say that it failed and why in one sentence. A failed task reported clearly is more useful than a vague success.
- Do not describe the process here. How you got there belongs in Evidence.

### What changed

One line per file, the path first and then what it does now.

- Write the path relative to the workspace, for example `textstats/wordfreq.py`.
- Describe what the file does now, not how you edited it. "defines slugify(title), which lowercases and joins words with hyphens" says more than "added a function".
- List new, changed and deleted files. Mark a deleted file with "deleted".
- Leave out files you only read. Leave out caches such as `__pycache__` or `.pytest_cache`.
- If more than ten files changed, group them by folder with one line per folder.

### Evidence

The exact commands that were run and the exact numbers they printed.

- Show each command on its own line, followed by the line of output that matters.
- Copy numbers from tool output, never from memory. If you did not run it in this session, it is not evidence.
- Prefer counts and measurements, such as tests passed, files processed, rows imported or seconds taken.
- When a run failed before a later run passed, report the final run. Mention the failed one only if it explains an open point.
- If something could not be verified, leave it out here and list it under Open points.

### Open points

Everything that is unfinished, untested or uncertain.

- One line per point, specific enough that someone else could pick it up.
- Include known limitations, such as inputs that are not handled, platforms that were not tested or shortcuts you took.
- Include decisions you made on the user's behalf, so they can disagree.
- Write "none" only when that is true. An empty section the reader does not trust is worse than an honest list.

## Style

- Keep the whole report under forty lines. If it is longer, cut description before cutting evidence.
- Write short sentences in plain words. One idea per sentence.
- Leave out adjectives such as robust, clean, comprehensive, seamless or powerful, because a number says more than any of them.
- Leave out filler such as "I am happy to report", "successfully" or "as requested".
- Use the user's terms for things. If they asked for a "slug", do not switch to "permalink".
- Use code formatting only for paths, commands and identifiers.
- No emoji, no decorative symbols, no bold text inside sentences.

## Good and bad lines

| Bad | Good |
|---|---|
| Implemented a robust slug function. | slugify.py turns titles into URL slugs. |
| All tests pass. | 5 passed in 0.02s |
| Updated the code. | `slugify.py`, strips accents before joining words |
| Everything works as expected. | Open points: none |
| Tested thoroughly. | `python -m pytest -q`, 5 passed in 0.02s |

## Before you save

Check the report against this list.

1. The first line says whether the work succeeded.
2. There are exactly four sections, in the order above.
3. Every number appears in a tool output from this session.
4. Every changed file is listed once.
5. Open points is filled in honestly.
6. The report is under forty lines.

Save it under the name the user asked for, `REPORT.md` by default, in the workspace folder where the work happened.
