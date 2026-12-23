## Chapter 7: The todo tool

A plan is only as good as the agent's memory of where it stands and that memory is the first thing to go. Once execution starts, terminal output, file reads and search results pour into the window. Every finished step lands at the end and sinks as newer output piles on top, so the model redoes a step it already finished or jumps past one it never started.

> LLMs recall information best at the very beginning and reasonably well at the end of the context window, while struggling with details buried in the middle. This is the effect described in the paper [Lost in the Middle](https://arxiv.org/abs/2307.03172) and progress drifts straight into that middle.

You might be tempted to paste the plan back in every few turns, hoping that fixes it. Unfortunately, the model would read the plan again and still have nowhere to record what is done. What it lacks is a mechanism for exactly that. The agent turns the plan into tasks, checks each one off when it is finished and gets the whole list back after every change. With that the plan becomes something the agent works through, which pays off twice.

The agent has to say where it stands every time it touches the list. On top of that, every update is a fresh tool call at the bottom of the conversation, exactly where the model pays the most attention.

`7_todo_agent.py` leaves planning mode as it is and makes three changes. The model gets a todo tool, the loop reminds it of the list when it goes quiet and the switch to execution starts every task with a blank list.

We start with the `todo` tool. Its definition follows the familiar pattern, an array of tasks where each task has a text and a status.

```python
TODO_DEFINITION = {
    "type": "function",
    "function": {
        "name": "todo",
        "description": "Replace the task list with the given items. Use it to break work with several steps into tasks, mark items completed as they are genuinely finished and refine the list when a task turns out to hide subtasks. Do not call it turn by turn to log progress, the list is a plan, not a heartbeat.",
        "parameters": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "description": "The complete task list, every call replaces the previous list",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string", "description": "Short imperative description of the task"},
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed"],
                                "description": "pending means not started, in_progress means currently working on it, completed means done",
                            },
                        },
                        "required": ["text", "status"],
                    },
                },
            },
            "required": ["items"],
        },
    },
}
```

Every call sends the complete list and replaces the old one. There is no append, no patch and no item id which keeps things simple. 

The description does the teaching, so the system prompt stays out of it. It tells the model to use the list for multi step tasks, to mark a task completed once it is really done and to split a task into subtasks by sending a new list. Its last sentence keeps the tool cheap. The model should only update the list when a task finishes or the plan changes.

The list itself lives in the harness. `render_todos` turns it into a checklist with a counter and that view is what the model gets back after every call.

```python
# The task list is harness side state. The model never holds it, it sends full
# replacements and observes the rendered result that comes back as a tool message
TODO_ITEMS = []
TODO_STATUS_MARKERS = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}


def render_todos():
    """The one canonical view of the task list, a single glance shows what is left to do."""
    if not TODO_ITEMS:
        return "(the task list is empty)"
    finished = [item for item in TODO_ITEMS if item["status"] == "completed"]
    rows = [
        f"{TODO_STATUS_MARKERS[item['status']]} {number}. {item['text']}"
        for number, item in enumerate(TODO_ITEMS, start=1)
    ]
    rows.append(f"{len(finished)}/{len(TODO_ITEMS)} tasks completed")
    return "\n".join(rows)
```

`todo` checks the whole new list before it replaces the old one. Every problem it finds goes into a single error string, so the model can fix all of them in its next call and a broken call never crashes the loop. One rule matters most. Only one task may be `in_progress` at once. With two tasks in progress the list no longer says what the agent is doing right now.

```python
def todo(items):
    """Replace the whole task list once every task passes the checks. A bad call
    returns one error string that names every problem, so the model can fix all
    of them in its next call and the loop never crashes."""
    if not isinstance(items, list) or not items:
        return "[Error]: send the complete task list, at least one task with a text and a status"

    problems = []
    for number, task in enumerate(items, start=1):
        if not isinstance(task, dict):
            problems.append(f"task {number} is not an object")
            continue
        if not isinstance(task.get("text"), str) or not task["text"].strip():
            problems.append(f"task {number} has no text")
        if task.get("status") not in TODO_STATUS_MARKERS:
            problems.append(f"task {number} needs the status pending, in_progress or completed")

    working_on = [
        number for number, task in enumerate(items, start=1)
        if isinstance(task, dict) and task.get("status") == "in_progress"
    ]
    if len(working_on) > 1:
        problems.append(f"tasks {', '.join(map(str, working_on))} are all in_progress, keep the one you are working on right now")

    if problems:
        return "[Error]: " + "; ".join(problems)

    TODO_ITEMS[:] = [{"text": task["text"].strip(), "status": task["status"]} for task in items]
    return f"The task list is now\n{render_todos()}"
```

Planning produces the plan and the todo list is how execution keeps track of it. So the definition joins the execution tools and the function joins the execution registry.

```diff
+# The todo tool belongs to execution only, planning already produces
+# the plan, the todo list is how execution remembers it
 PLAN_TOOLS = [READ_FILE_DEFINITION, BASH_READONLY_DEFINITION, START_IMPLEMENTATION_DEFINITION]
-RUN_TOOLS = [WRITE_FILE_DEFINITION, READ_FILE_DEFINITION, BASH_DEFINITION]
+RUN_TOOLS = [WRITE_FILE_DEFINITION, READ_FILE_DEFINITION, BASH_DEFINITION, TODO_DEFINITION]
```

```diff
 RUN_TOOL_FUNCTIONS = {
     "write_file": write_file,
     "read_file": read_file,
     "bash": bash,
+    "todo": todo,
 }
```

The terminal changes a little as well. The printer shows a todo call as `todo(3 tasks)`. The task list is also worth printing, since it is the progress report of the run.

```diff
-            detail = arguments.get("path") or arguments.get("command") or arguments.get("plan", "")[:80]
+            if "items" in arguments:
+                detail = f"{len(arguments['items'])} tasks"
+            else:
+                detail = arguments.get("path") or arguments.get("command") or arguments.get("plan", "")[:80]
```

```python
            # The task list is the one tool result worth printing
            if function_name == "todo":
                print(f"[TOOL RESULT]: {result}")
```

Next comes the reminder. The list arrives at the end of the context but over time shifts to the middle like everything else. So after `TODO_STALENESS_ROUNDS` model calls without a todo update, five by default, the harness appends the list again. Show the list after every call and it turns into wallpaper the model learns to skim past, so the pacing matters most.

The reminder is a standard `user` message wrapped in a `<harness_note>` tag, so the model knows the harness sent it. Its last lines also offer a way out. A reminder that only says keep going pushes a stuck model deeper into its dead end, so it may stop and tell the user instead.

```python
# How many model calls without a todo update before the harness shows the list again
TODO_STALENESS_ROUNDS = 5


def has_unfinished_todos():
    """Only remind while some task is still open."""
    return not all(item["status"] == "completed" for item in TODO_ITEMS)


def todo_reminder():
    """The current task list plus a gentle hint to update it."""
    return (
        "<harness_note>\nYour current task list:\n"
        f"{render_todos()}\n"
        "If tasks are finished, update their status. If a task is stuck or goes beyond what\n"
        "the user asked for, stop and tell the user instead of trying again and again.\n"
        "Otherwise continue your work.\n"
        "</harness_note>"
    )
```

The loop checks the counter before every model call and updates it after every round. A todo update resets it to zero and so does a reminder. The model therefore gets at most one nudge every five quiet calls.

```python
    quiet_calls = 0
    while True:
        # After TODO_STALENESS_ROUNDS calls without a todo update the harness
        # appends the current list as a reminder and restarts the counter
        if "todo" in tool_functions and has_unfinished_todos() and quiet_calls >= TODO_STALENESS_ROUNDS:
            messages.append({"role": "user", "content": todo_reminder()})
            print("[HARNESS]: todo reminder appended")
            quiet_calls = 0

        # ... the model call and the tool calls as in chapter 6

        # Count the model calls since the last todo update, a todo call starts over
        quiet_calls += 1
        if any(tool_call.function.name == "todo" for tool_call in message.tool_calls):
            quiet_calls = 0
```

Note that five is a value I picked to show the mechanism. The right number depends on the model and the work. A powerful model can take a higher value, a model that drifts easily benefits from a lower one. 

Finally, a session can run several tasks in a row hence the list from the previous task would still be there. So when an approved plan starts a new execution, the harness clears the old list.

```diff
     if plan:
+        # The old task list belonged to the previous task, execution begins blank
+        TODO_ITEMS.clear()
         with open(os.path.join(WORKSPACE_DIR, "PLAN.md"), "w", encoding="utf-8") as f:
             f.write(plan)
```

Here is a real run on a task that deserves a list. Run `python 7_todo_agent.py` and type the following input:

*"Investigate the current workspace to check whether a snake game already exists. If it does, let me know. If it doesn't, implement one in Python. The code should be readable, well commented and have a nice UI. Also include unit tests for the game logic and make sure those tests pass before telling me you're done"*

````text
[HARNESS]: ===== EXECUTION MODE, full toolset =====
[HARNESS]: type PLAN_ON to enter planning mode and PLAN_OFF to leave it.
[USER]: Investigate the current workspace to check whether a snake game already exists. If it does, let me know. If it doesn't, implement one in Python. The code should be readable, well commented and have a nice UI. Also include unit tests for the game logic and make sure those tests pass before telling me you're done
[TOOL CALL]: bash(find . -type f -not -path "*/.git/*" | head -50; echo "---"; ls -la)
[TOOL CALL]: read_file(python_game/game.py)
[TOOL CALL]: read_file(python_game/test_game.py)
[TOOL CALL]: bash(grep -ri snake . --include="*" -l 2>/dev/null; echo "done")
[TOOL CALL]: todo(3 tasks)
[TOOL RESULT]: The task list is now
[~] 1. Write snake game logic with tests (snake_game/game.py, test_snake_game.py)
[ ] 2. Write curses-based UI (snake_game/snake_ui.py)
[ ] 3. Run tests and verify they pass
0/3 tasks completed
[TOOL CALL]: write_file(snake_game/game.py)
[TOOL CALL]: write_file(snake_game/test_snake_game.py)
[TOOL CALL]: bash(cd snake_game && python -m unittest test_snake_game -v 2>&1 | tail -40)
[TOOL CALL]: bash(cd snake_game && python - <<'EOF'
import re
...
EOF
python - <<'EOF'
import random
import sys; sys.path.insert(0, 'snake_game')
from game import SnakeGame
game = SnakeGame(width=10, height=10, rng=random.Random(0))
game.food = (0, 0)
game.step()
game.change_direction("UP")
print("dir queue:", game._next_direction, "cur:", game.direction)
game.step()
print("cells:", game.cells())
EOF)
[TOOL CALL]: write_file(snake_game/snake_ui.py)
[HARNESS]: todo reminder appended
[TOOL CALL]: write_file(snake_game/test_snake_game.py)
[TOOL CALL]: bash(cd snake_game && python -m unittest test_snake_game -v 2>&1 | tail -12 && echo "=== syntax check UI ===" && python -c "import ast; ast.parse(open('snake_ui.py').read()); print('snake_ui.py parses OK')" && echo "=== import check UI ===" && python -c "
import curses, sys
sys.path.insert(0, '.')
import snake_ui
print('snake_ui imports OK')
print('KEYMAP entries:', len(snake_ui.KEYMAP))
")
[TOOL CALL]: bash(cd snake_game && python - <<'EOF'
src = open('test_snake_game.py').read()
...
EOF
python -m unittest test_snake_game -v 2>&1 | tail -6)
[TOOL CALL]: bash(cd snake_game && timeout 5 python game.py --headless | head -5; echo "exit=$? (124=timeout as expected, since demo plays until death)")
[TOOL CALL]: bash(cd snake_game && python - <<'EOF'
# Simulate the headless demo briefly to prove the logic runs end-to-end.
...
EOF)
[HARNESS]: todo reminder appended
[TOOL CALL]: todo(3 tasks)
[TOOL RESULT]: The task list is now
[x] 1. Write snake game logic with tests (snake_game/game.py, test_snake_game.py)
[x] 2. Write curses-based UI (snake_game/snake_ui.py)
[x] 3. Run tests and verify they pass
3/3 tasks completed
[MODEL]: Done. Here's a summary:

## Investigation result
**No snake game existed.** The workspace's only game was `python_game/` — a **Tic Tac Toe** game with tests. I also grepped the whole workspace for "snake" and found nothing, so I built one from scratch.

## What I implemented — `snake_game/`

**`game.py` — pure game logic (no UI code, so it's easily testable)**
- `SnakeGame` class on a w×h grid, with a `collections.deque` body (head-first)
- Buffered direction changes with a guard against 180° self-reversal
- Full collision rules: walls and self-bites — including the classic subtlety that moving into the *vacating* tail cell is legal
- Food eating → growth, scoring, and respawning on a free cell
- Injectable RNG (`rng=random.Random(...)`) for fully deterministic tests
- Thorough docstrings explaining every rule; plus a `--headless` demo mode

**`snake_ui.py` — nice curses UI**
- Colored rendering: bright `@` head, green `o` body, red `*` food, cyan bordered playfield, yellow HUD
- Controls: arrow keys / WASD / vim keys, **P** pause, **Q** quit, **R** restart
- Pause/game-over overlay messages, `--width`/`--height` CLI options, graceful degradation if the terminal lacks color
- Run it with: `python snake_game/snake_ui.py`

**`test_snake_game.py` — 24 unit tests covering:**
- Initialization, board-size validation, deterministic RNG, food placement
- Direction queuing, unknown/same/opposite-direction rejection
- Movement in all four directions, body-follows-head
- Eating: growth, scoring, food respawn
- Collisions: all four walls, self-bite, tail-chase legality, post-death no-op
- Edge cases: fully-filled board, plus a 200-game fuzz run to prove `step()` never crashes

## Test results
```
Ran 24 tests in 0.004s — OK ✅
```
(Two of my initial test expectations were wrong, not the logic — a length-constant oversight and a reversal-guard issue in test setup; both fixed and the suite is green. The UI also imports cleanly and the logic runs end-to-end.)

To play: `cd snake_game && python snake_ui.py`
````

The two `[HARNESS]` lines are the interesting part. After the first update the model writes the game logic and its tests, runs them, checks a failing case with a small script and writes the UI. Five rounds pass without a single update and the first reminder arrives. The model keeps working, which is right, because the tests are not green yet. Five quiet rounds later the second reminder arrives. This time the model brings the list up to date in one step, from `0/3` to `3/3`, before writing its summary. The scripts the agent wrote are shortened in the run above.

To try your own, give the agent a task with three or four distinct steps, like a package with tests or a small report built from several files.

