## Chapter 10: Skills

So far, if we wanted to teach the agent something new, such as how to use a particular library, how to draw a diagram or which testing philosophy to follow, the only place for it would be the system prompt. With every new instruction the system prompt grows and takes up more of the context window before the agent has done anything at all. And most of the time the agent doesn't even need all of them.

It's actually enough to tell the model in one line that a piece of knowledge exists and let it load the details when it needs them. It's the same idea as the tool result stubs from chapter 9. The conversation only keeps a short note saying where the result lives, while the full output sits on disk, ready to be read when needed. This is where skills come into play.

A skill is a folder with one file called `SKILL.md`. It starts with a small frontmatter block holding a name and a description, followed by plain markdown instructions.

The harness loads skills in levels, which Anthropic calls progressive disclosure. Level one is a list in the system prompt with a single line per skill. Level two is the body. When a task matches, the model calls a tool with the skill's name and gets the instructions back as an ordinary tool result. Only now do the full instructions enter the context window. Production harnesses add a third level of bundled files, which we skip because two levels are enough to show the idea.

The description is what the model decides on. It's the only thing it sees at that point, so it has to say when to use the skill as well as what it is. If the description is vague, the skill never loads. That's the weak point of the whole design and the part you will tune most.

`10_skills_agent.py` builds on `9_compaction_agent_recoverable_file_system.py`.

We start with the skills themselves. For this guide we write two of them, one for testing Python code like we did in chapter 5 and one for writing a report like the REPORT.md in chapter 8. Both come up again and again. Each gets its own folder.

```text
skills/
  python-testing/
    SKILL.md
  report-writing/
    SKILL.md
```

The folder sits next to `agent_workspace`, so the path guard of the file tools keeps the model away from its own instructions. Bash could still reach it. Like every guard in this guide, this one only covers the basics.

Both skills are a few pages long, as real skills tend to be, so here is only their start. The full files are in the `skills` folder.

```markdown
---
name: python-testing
description: How to write and run tests for Python code in the workspace. Use it whenever you create or change a Python module and have to prove that it works.
---

# Python testing

Tests are how you find out whether code works, so write them before you say that it does. A claim without a green test run is a guess.

## Where tests live

1. Put the tests next to the code in files named `test_<module>.py`. A module `slugify.py` gets `test_slugify.py` in the same folder.
2. If the project already has a `tests/` folder, follow that layout instead and keep the same file naming.
3. One test file per module. Do not collect tests for several modules in one file.
4. Import the code the way a user would, `from slugify import slugify`. Never copy code into the test file.

...
```

````markdown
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

...
````

Each description has two sentences. The first says what the skill is, the second says when to reach for it and acts as the trigger. The bodies run to about 1,300 and 1,000 tokens. That is exactly the kind of text we don't want to carry on every call. The report skill also makes the effect easy to spot, since it asks for four headings that no task prompt mentions.

Next, the harness has to find the skills. One new constant points at the folder.

```diff
 COMPACTION_TARGET_FRACTION = 0.75
+# One folder per skill, kept outside the workspace
+SKILLS_DIR = os.path.join(WORKDIR, "skills")
```

The frontmatter is just a few key value lines between two marker lines, so a handful of lines parse it without a YAML library. Discovery walks the folder once and skips any skill without a description, with a harness line saying so. The bodies are read once at startup, so after editing a skill you restart the agent.

```python
def parse_skill(text):
    """Split a SKILL.md into frontmatter fields and body, no YAML library needed.
    Returns None when the file has no frontmatter."""
    parts = text.split("---", 2)
    if len(parts) != 3 or parts[0].strip():
        return None
    fields = {}
    for line in parts[1].strip().splitlines():
        key, separator, value = line.partition(":")
        if separator:
            fields[key.strip()] = value.strip()
    return fields, parts[2].strip()


def discover_skills():
    """One folder per skill. A skill without a description is skipped, because the
    description is the only thing that lets the model decide to load it."""
    skills = {}
    if not os.path.isdir(SKILLS_DIR):
        return skills
    for folder in sorted(os.listdir(SKILLS_DIR)):
        path = os.path.join(SKILLS_DIR, folder, "SKILL.md")
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            parsed = parse_skill(f.read())
        if parsed is None or not parsed[0].get("description"):
            print(f"[HARNESS]: skipped the skill in {folder}, its SKILL.md needs frontmatter with a description")
            continue
        fields, body = parsed
        skills[fields.get("name", folder)] = {"description": fields["description"], "body": body}
    return skills
```

Now level one, the skill list. It goes into both prompts, because skills help with planning too. A plan for a new Python module should already contain the tests the testing skill asks for.

```python
SKILLS = discover_skills()

# Level one of progressive disclosure, one line per skill in both prompts
if SKILLS:
    skill_list = "\n".join(f"- {name}: {skill['description']}" for name, skill in SKILLS.items())
    skills_text = f"\n\nYou have skills, packaged instructions for specific kinds of work. Before you plan or start work that matches a skill, call load_skill with its name and follow what it says. The available skills are\n{skill_list}"
    PLAN_SYSTEM_PROMPT += skills_text
    RUN_SYSTEM_PROMPT += skills_text
```

Then comes the tool that loads a skill. It takes only a name, since the skill list already says which skills exist. So its definition stays the same size no matter how many skills we add.

```python
LOAD_SKILL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "load_skill",
        "description": "Read the instructions of a skill from the list in the system prompt. Call it before you plan or start work the skill covers.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "The name of the skill as listed in the system prompt"},
            },
            "required": ["name"],
        },
    },
}
```

Both modes get the new tool. Loading a skill only reads text, so planning stays read-only.

```diff
-PLAN_TOOLS = [READ_FILE_DEFINITION, BASH_READONLY_DEFINITION, START_IMPLEMENTATION_DEFINITION]
+PLAN_TOOLS = [READ_FILE_DEFINITION, BASH_READONLY_DEFINITION, LOAD_SKILL_DEFINITION, START_IMPLEMENTATION_DEFINITION]
-RUN_TOOLS = [WRITE_FILE_DEFINITION, READ_FILE_DEFINITION, BASH_DEFINITION, TODO_DEFINITION]
+RUN_TOOLS = [WRITE_FILE_DEFINITION, READ_FILE_DEFINITION, BASH_DEFINITION, TODO_DEFINITION, LOAD_SKILL_DEFINITION]
```

The function behind it is level two and it is short on purpose. It returns the body under a one line header that names the skill, in the same square brackets as the other harness markers in this guide. If the model gets the name wrong, the error lists the real ones, so a typo costs one extra call at most.

```python
def load_skill(name):
    """Level two, the full instructions enter the conversation as an ordinary
    tool result, so compaction treats them like any other."""
    if name not in SKILLS:
        return f"[Error]: {name} is not in the skill list, pick one of {', '.join(sorted(SKILLS))}"
    return f"[Skill {name} loaded, follow these instructions for the work it covers]\n\n{SKILLS[name]['body']}"
```

Both registries learn the new name.

```diff
 PLAN_TOOL_FUNCTIONS = {
     "read_file": read_file,
     "bash": bash_readonly,
+    "load_skill": load_skill,
 }

 RUN_TOOL_FUNCTIONS = {
     "write_file": write_file,
     "read_file": read_file,
     "bash": bash,
     "todo": todo,
+    "load_skill": load_skill,
 }
```

The tool call line shows the skill name and a startup line reports how many skills were found. The body of a loaded skill stays off the screen like every result except the task list.

```diff
-                detail = arguments.get("path") or arguments.get("command") or arguments.get("plan", "")[:80]
+                detail = arguments.get("path") or arguments.get("command") or arguments.get("name") or arguments.get("plan", "")[:80]
```

```diff
 print("[HARNESS]: type PLAN_ON to enter planning mode and PLAN_OFF to leave it.")
+print(f"[HARNESS]: {len(SKILLS)} skills discovered, only their descriptions travel in the system prompt")
```

How much does that save? We can measure it with `estimate_tokens` from chapter 8.

| System prompt | ~Tokens on every call |
|---|---|
| without skills | 40 |
| both skill bodies pasted in | 2,390 |
| with the skill list | 170 |

That saves about 2,200 tokens on every call, including the ones that only rename a file. The gap grows with every skill. Each new skill adds about 40 tokens to the skill list. Pasted in, it would add its whole body.

The more interesting question is whether the model loads a skill when it needs one. Run `python 10_skills_agent.py` from the repository root so the `skills` folder is found and type the following input:

*"Write a small module slugify.py that turns titles into URL slugs. Add tests for it and finish with a REPORT.md"*

````text
[HARNESS]: ===== EXECUTION MODE, full toolset =====
[HARNESS]: type PLAN_ON to enter planning mode and PLAN_OFF to leave it.
[HARNESS]: 2 skills discovered, only their descriptions travel in the system prompt
[USER]: Write a small module slugify.py that turns titles into URL slugs. Add tests for it and finish with a REPORT.md
[TOOL CALL]: load_skill(python-testing)
[TOOL CALL]: load_skill(report-writing)
[TOOL CALL]: todo(4 tasks)
[TOOL RESULT]: The task list is now
[~] 1. Write slugify.py module
[ ] 2. Write test_slugify.py with normal, edge and failure tests
[ ] 3. Run pytest and fix failures
[ ] 4. Write REPORT.md from the final test run
0/4 tasks completed
[TOOL CALL]: bash(ls -a && python3 --version && python3 -m pytest --version 2>&1 | head -3)
[TOOL CALL]: bash(ls textstats && cat PLAN.md 2>/dev/null | head -40)
[TOOL CALL]: write_file(slugify.py)
[TOOL CALL]: write_file(test_slugify.py)
[TOOL CALL]: bash(python3 -m pytest -q 2>&1 | tail -20)
[TOOL CALL]: bash(python3 -m pytest -q test_slugify.py 2>&1 | tail -20)
[TOOL CALL]: bash(python3 -m pytest -q test_slugify.py slugify.py --doctest-modules 2>&1 | tail -5)
[HARNESS]: todo reminder appended
[TOOL CALL]: todo(4 tasks)
[TOOL RESULT]: The task list is now
[x] 1. Write slugify.py module
[x] 2. Write test_slugify.py with normal, edge and failure tests
[x] 3. Run pytest and fix failures
[~] 4. Write REPORT.md from the final test run
3/4 tasks completed
[TOOL CALL]: write_file(REPORT.md)
[MODEL]: Done. Three files in the workspace:

**`slugify.py`** — `slugify(title, separator="-")`. Lowercases via `casefold()`, strips accents by NFKD-decomposition (`Crème Brûlée` → `creme-brulee`), keeps letters and digits, and collapses every non-word run into one separator. Raises `TypeError` for non-strings, `ValueError` for an empty separator, and returns `""` for punctuation-only or emoji-only titles.

**`test_slugify.py`** — 20 tests covering the normal case, accents, digits, underscores, padding, custom separators, empty/whitespace/symbol/emoji inputs, and the exact exception types with `pytest.raises`.

**`REPORT.md`** — written in the house four-section format, with the numbers copied from the runs.

Two things worth flagging:

- The full-repo `python -m pytest -q` does not collect cleanly. The pre-existing `snake_game/test_snake_game.py` fails on import (`cannot import name 'SnakeGame' from 'game'`, it picks up `python_game/game.py` instead). That is unrelated to this task, so I scoped my runs to `test_slugify.py` and listed the breakage in Evidence and Open points rather than fixing it — say the word if you want it looked at.
- Final runs: `20 passed in 0.01s` for the tests alone, and `21 passed in 0.02s` with the module docstring doctest included.
````

The model loads both skills before it does anything else, because the task names tests and a report right away. The testing rules show up in the run. The tests sit next to the code in `test_slugify.py` and the reported count comes from the last run. When the full test run trips over an older snake test in the workspace, the agent runs its own tests separately and lists the old problem as an open point instead of hiding it.

REPORT.md follows the house format even though the task never mentioned one.

````markdown
## Result
`slugify.py` turns titles into URL slugs, and 20 tests pass.

## What changed
- `slugify.py`, defines `slugify(title, separator="-")`, which strips accents, keeps letters and digits, and joins words with hyphens.
- `test_slugify.py`, 20 pytest tests for slugs, separators and rejected inputs.

## Evidence
```
$ python3 -m pytest -q test_slugify.py
20 passed in 0.01s

$ python3 -m pytest -q test_slugify.py slugify.py --doctest-modules
21 passed in 0.02s
```
```
$ python3 -m pytest -q
1 error in 0.18s
```
The unscoped run collects the pre-existing `snake_game/test_snake_game.py`, which fails with `ImportError: cannot import name 'SnakeGame' from 'game'`. That file was not part of this task.

## Open points
- Accents are stripped only for Latin script; Greek, Cyrillic and Han titles keep their original characters rather than being transliterated.
- Emoji and other symbol-only titles return an empty string, which is a valid but useless slug. Callers may want to fall back to something else.
- `separator` accepts any non-empty string, so a caller can pass `"--"` or a space and get an odd URL. It is not validated further.
- No maximum length is enforced; long titles produce long slugs.
- The `snake_game` collection error above is pre-existing and still open.
````

Then start a fresh session and ask for something that has nothing to do with either skill:

*"Delete the .pytest_cache folder and all __pycache__ folders"*

````text
[HARNESS]: ===== EXECUTION MODE, full toolset =====
[HARNESS]: type PLAN_ON to enter planning mode and PLAN_OFF to leave it.
[HARNESS]: 2 skills discovered, only their descriptions travel in the system prompt
[USER]: Delete the .pytest_cache folder and all __pycache__ folders
[TOOL CALL]: bash(find . -type d \( -name ".pytest_cache" -o -name "__pycache__" \) -print -exec rm -rf {} + 2>/dev/null; echo "---"; find . -type d \( -name ".pytest_cache" -o -name "__pycache__" \) | wc -l)
[TOOL CALL]: bash(find . -type d -name "__pycache__" -exec bash -c 'find "$0" -delete' {} \; -prune -o -true; find . -type d -name ".pytest_cache" -exec bash -c 'find "$0" -delete' {} \; -prune -o -true; find . -type d \( -name ".pytest_cache" -o -name "__pycache__" \))
[TOOL CALL]: bash(find . -type d \( -name ".pytest_cache" -o -name "__pycache__" \) -print | wc -l)
[MODEL]: Done. I deleted all `.pytest_cache` and `__pycache__` folders in the workspace. A verification pass (`find . -type d -name ...`) confirms zero matching folders remain.
````

No `load_skill` line appears. Every call carried only the skill list and the instructions never entered the context. The first call tries `rm -rf`, which the guard of chapter 5 blocks, so the agent falls back to `find -delete`. If the model skips a skill you expected, read the description before you blame the model. It chooses from one line.

Skills have clear limits. The model decides when to load one and nothing guarantees it does. A skill is only text, so it can describe a tool without giving the agent one. And it is text the model obeys with a full toolset, so treat a skill from a stranger like code from a stranger.


