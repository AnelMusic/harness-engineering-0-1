## Chapter 5: Your first (truly) powerful agent, thanks to bash

With the loop in place, the most natural way to make our agent more powerful is to give it new capabilities. So far every new capability meant a custom tool built in the same three steps:
- Define a schema
- Implement a function 
- Register it 

That scales fine a couple of tools but a serious coding assistant needs to search across files, edit text, run tests, install dependencies, inspect processes and dozens of other things a developer does in a terminal. Writing a custom tool for each of those is possible but it comes at a price. Every definition gets serialized into the prompt on every request, so each new tool permanently eats into the context window we need for the actual conversation.

The way out is a single `bash` definition that replaces an entire library of custom file, search and package management tools. This works because grep, sed, git, pip and every other Unix utility already exist on the system. The model alreadyu understands these utilities from its training data and can use them the moment it reaches a shell. 

Handing the model the same general purpose environment a human developer works in lets it combine existing utilities however the task requires.

`5_bash_agent.py` extends `4_simplest_agent_loop.py` with exactly this capability. The loop, system prompt and both file tools carry over unchanged. We add the shell as a new tool definition, give it an implementation wrapped in basic guardrails and wire it into the registry.

The definition follows the same pattern our existing tools already established. One capability, one JSON schema, one string parameter.

```python
BASH_DEFINITION = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a bash command inside the agent_workspace workspace and return its output",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command to execute"},
            },
            "required": ["command"],
        },
    },
}
```

The toolset grows by exactly one entry and this is all the loop ever learns about bash.

```diff
-TOOLS = [WRITE_FILE_DEFINITION, READ_FILE_DEFINITION]
+TOOLS = [WRITE_FILE_DEFINITION, READ_FILE_DEFINITION, BASH_DEFINITION]
```

On the implementation side `subprocess` joins the imports. The tool hands the command to `bash -c`, which is already on every Linux and macOS machine.

Remember, a shell can reach everything you can reach. Therefore, before anything executes, the command is checked against a blacklist of clearly destructive patterns, covering recursive force deletes, raw disk writes, disk formats, shutdowns, fork bombs and the classic trick of piping a download straight into a shell. If there is a match, the model gets an error back and may decide to look for a safer route.

```python
# The guard, destructive patterns are blacklisted before anything executes
BASH_TIMEOUT = 180
MAX_OUTPUT_CHARS = 8000
HEAD_CHARS = 2000
TAIL_CHARS = MAX_OUTPUT_CHARS - HEAD_CHARS
DANGEROUS_PATTERNS = [
    "rm -rf", "rm -fr", "rmdir /s", "del /f", "del /s", "format c",
    "mkfs", "dd if=", "shutdown", ":(){", "| sh", "| bash",
]


def bash(command):
    lowered = command.lower()
    for pattern in DANGEROUS_PATTERNS:
        if pattern in lowered:
            return f"[Error]: the command was blocked by the safety guard, it contains the blacklisted pattern {pattern}"

    try:
        completed = subprocess.run(
            ["bash", "-c", command],
            cwd=WORKSPACE_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=BASH_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return f"[Error]: the command did not finish within {BASH_TIMEOUT} seconds"

    output = completed.stdout + completed.stderr
    if len(output) > MAX_OUTPUT_CHARS:
        # The tail gets the larger share, errors and results live at the end
        output = (
            output[:HEAD_CHARS]
            + f"\n... [{len(output) - MAX_OUTPUT_CHARS} characters omitted from the middle, first {HEAD_CHARS} and last {TAIL_CHARS} shown] ...\n"
            + output[-TAIL_CHARS:]
        )
    return f"exit code {completed.returncode}\n{output}"
```

Three arguments of the subprocess call are worth a closer look. `cwd=WORKSPACE_DIR` makes every command start inside our workspace folder. The 180 second `timeout` stops a hanging process from freezing the whole script. Finally, `encoding="utf-8"` with `errors="replace"` keeps the output readable when a command prints bytes that are not valid UTF-8, so they show up as replacement characters instead of crashing the tool.

One more detail is the output cap. A noisy command should not flood the agent's context, so output stops at 8000 characters. The cap keeps both ends instead of cutting the tail. The first 2000 characters show what the command started doing and the last 6000 carry what usually matters including errors, test summaries and final results. The marker in between says how much was cut, so the model knows the output was trimmed and did not simply end. This should serve as a sensible baseline.

Again, the wiring is trivial. One entry joins the registry and the tool call printer inside the loop learns to also show the command argument.

```diff
 TOOL_FUNCTIONS = {
     "write_file": write_file,
     "read_file": read_file,
+    "bash": bash,
 }
```

```diff
-print(f"[TOOL CALL]: {function_name}({arguments.get('path', '')})")
+print(f"[TOOL CALL]: {function_name}({arguments.get('path') or arguments.get('command', '')})")
```

The difference is best felt rather than explained, so give the agent a whole mini project by running `python 5_bash_agent.py`. A session might look like this. Long test output and the scripts the agent wrote are shortened.

````text
[USER INPUT]: Create a directory named python_game and build a simple terminal based tic tac toe game inside it as game.py. Add a small unit test file test_game.py that covers the core game logic. Run the tests and show me the output. If any test fails, fix the game and rerun until everything passes. Once all tests pass, confirm you are done and summarize what you built.
[TOOL CALL]: bash(mkdir -p python_game && ls -la && python3 --version)
[TOOL RESULT]: exit code 0
total 32
drwxr-xr-x@  7 user  wheel  224 Dec 22 13:18 .
drwxr-xr-x@ 18 user  wheel  576 Dec 22 13:17 ..
-rw-r--r--@  1 user  wheel   18 Dec 22 13:17 SAMPLE_INPUT_1.txt
-rw-r--r--@  1 user  wheel   21 Dec 22 13:17 SAMPLE_INPUT_2_SPANISH.txt
-rw-r--r--@  1 user  wheel   72 Dec 22 13:17 goodbye.py
-rw-r--r--@  1 user  wheel   70 Dec 22 13:17 hello.py
drwxr-xr-x@  2 user  wheel   64 Dec 22 13:18 python_game
Python 3.12.15

[TOOL CALL]: write_file(python_game/game.py)
[TOOL RESULT]: [write_file tool output]: Wrote 5177 characters to agent_workspace/python_game/game.py

[TOOL CALL]: write_file(python_game/test_game.py)
[TOOL RESULT]: [write_file tool output]: Wrote 6798 characters to agent_workspace/python_game/test_game.py

[TOOL CALL]: write_file(python_game/test_game.py)
[TOOL RESULT]: [write_file tool output]: Wrote 6660 characters to agent_workspace/python_game/test_game.py

[TOOL CALL]: bash(cd python_game && python3 -m unittest test_game -v 2>&1)
[TOOL RESULT]: exit code 1
test_board_starts_empty_with_nine_cells (test_game.TestBoardCreation.test_board_starts_empty_with_nine_cells) ... ok
test_create_board_returns_independent_copies (test_game.TestBoardCreation.test_create_board_returns_independent_copies) ... ok
test_anti_diagonal_win (test_game.TestCheckWinner.test_anti_diagonal_win) ... FAIL
test_column_win (test_game.TestCheckWinner.test_column_win) ... ok
test_diagonal_win (test_game.TestCheckWinner.test_diagonal_win) ... ok
test_empty_line_is_not_a_win (test_game.TestCheckWinner.test_empty_line_is_not_a_win) ... ok
...
----------------------------------------------------------------------
Ran 33 tests in 0.003s

FAILED (failures=4)

[TOOL CALL]: bash(cd python_game && python3 - <<'EOF'
import re
...
EOF)
[TOOL RESULT]: exit code 0
game.py patched

[TOOL CALL]: bash(cd python_game && python3 - <<'EOF'
src = open('test_game.py').read()
...
EOF)
[TOOL RESULT]: exit code 0
test_game.py patched

[TOOL CALL]: bash(cd python_game && python3 -m unittest test_game -v 2>&1)
[TOOL RESULT]: exit code 0
test_board_starts_empty_with_nine_cells (test_game.TestBoardCreation.test_board_starts_empty_with_nine_cells) ... ok
test_create_board_returns_independent_copies (test_game.TestBoardCreation.test_create_board_returns_independent_copies) ... ok
test_anti_diagonal_win (test_game.TestCheckWinner.test_anti_diagonal_win) ... ok
test_column_win (test_game.TestCheckWinner.test_column_win) ... ok
test_diagonal_win (test_game.TestCheckWinner.test_diagonal_win) ... ok
test_empty_line_is_not_a_win (test_game.TestCheckWinner.test_empty_line_is_not_a_win) ... ok
...
----------------------------------------------------------------------
Ran 33 tests in 0.001s

OK

[TOOL CALL]: bash(cd python_game && printf '1\n4\n2\n5\n3\n' | python3 game.py && echo "--- invalid input handling ---" && printf 'abc\n99\n1\n1\n7\n' | python3 game.py)
[TOOL RESULT]: exit code 1
Tic Tac Toe! Enter a cell number (1-9) to place your mark.
 1 | 2 | 3
---+---+---
 4 | 5 | 6
---+---+---
 7 | 8 | 9
...
  File "<project>/agent_workspace/python_game/game.py", line 160, in run_terminal_game
    raw = input(f"Player {player}, your move: ")
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
EOFError: EOF when reading a line

[TOOL CALL]: bash(cd python_game && python3 - <<'EOF'
src = open('game.py').read()
...
EOF)
[TOOL RESULT]: exit code 0
patched

[TOOL CALL]: bash(cd python_game && python3 -m unittest test_game -v 2>&1 | tail -25 && echo "=== EOF no longer crashes ===" && printf '1\n4\n' | python3 game.py | tail -2 && echo "=== exit code: $? ===")
[TOOL RESULT]: exit code 0
    with mock.patch("builtins.input", lambda _prompt="": next(stdin)):
                                                         ^^^^^^^^^^^
StopIteration

======================================================================
ERROR: test_rejects_taken_cell_and_rereads (test_game.TestTerminalLoop.test_rejects_taken_cell_and_rereads)
...
=== EOF no longer crashes ===
Player X, your move: 
Goodbye!
=== exit code: 0 ===

[TOOL CALL]: bash(cd python_game && python3 - <<'EOF'
import io
...
EOF)
[TOOL RESULT]: exit code 0
Tic Tac Toe! Enter a cell number (1-9) to place your mark.
 1 | 2 | 3
---+---+---
 4 | 5 | 6
---+---+---
 7 | 8 | 9
...
---+---+---
 7 | 8 | 9
Player X wins!
inputs consumed: ['1', '4', '2', '5', '3']

[TOOL CALL]: bash(cd python_game && python3 - <<'EOF'
import io
...
EOF
echo "=== iterating a StringIO yields WHOLE remaining string per call? ==="
python3 -c "
import io
s = io.StringIO('a\nb\nc\n')
print(repr(next(s)), repr(next(s)))
")
[TOOL RESULT]: exit code 0
Tic Tac Toe! Enter a cell number (1-9) to place your mark.
 1 | 2 | 3
---+---+---
 4 | 5 | 6
---+---+---
 7 | 8 | 9
...
 7 | 8 | 9
Player X wins!
=== iterating a StringIO yields WHOLE remaining string per call? ===
'a\n' 'b\n'

[TOOL CALL]: bash(cd python_game && python3 - <<'EOF'
import re
...
EOF
python3 -m unittest test_game -v 2>&1 | tail -18)
[TOOL RESULT]: exit code 0
harness rewritten
----------------------------------------------------------------------
Traceback (most recent call last):
  File "<project>/agent_workspace/python_game/test_game.py", line 202, in test_draw_is_reported
    self.assertIn("It's a draw!", output)
AssertionError: "It's a draw!" not found in 'Tic Tac Toe! Enter a cell number (1-9) to place your mark.\n 1 | 2 | 3\n---+---+---\n 4 | 5 | 6\n---+---+---\n 7 | 8 | 9\n X | 2 | 3\n---+---+---\n 4 | 5 | 6\n---+---+---\n 7 | 8 | 9\n X | O | 3\n---+---+---\n 4 | 5 | 6\n---+---+---\n 7 | 8 | 9\n X | O | X\n---+---+---\n 4 | 5 | 6\n---+---+---\n 7 | 8 | 9\n X | O | X\n---+---+---\n O | 5 | 6\n---+---+---\n 7 | 8 | 9\n X | O | X\n---+---+---\n O | X | 6\n---+---+---\n 7 | 8 | 9\n X | O | X\n---+---+---\n O | X | O\n---+---+---\n 7 | 8 | 9\n X | O | X\n---+---+---\n O | X | O\n---+---+---\n X | 8 | 9\nPlayer X wins!'
...
----------------------------------------------------------------------
Ran 38 tests in 0.017s

FAILED (failures=2)

[TOOL CALL]: bash(cd python_game && python3 - <<'EOF'
import game
...
EOF)
[TOOL RESULT]: exit code 0
draw cand: ['X1', 'O3', 'X2', 'O4', 'X5', 'O9', 'X6', 'O8', 'X7'] -> It's a draw!
win cand:  ['X1', 'taken:1', 'O2', 'X4', 'O5', 'X7'] -> Player X wins!

[TOOL CALL]: bash(cd python_game && python3 - <<'EOF'
src = open('test_game.py').read()
...
EOF
python3 -m unittest test_game -v 2>&1 | tail -20)
[TOOL RESULT]: exit code 0
fixtures corrected
test_invalid_inputs_return_none (test_game.TestParseMove.test_invalid_inputs_return_none) ... ok
test_one_through_nine_map_to_zero_eight (test_game.TestParseMove.test_one_through_nine_map_to_zero_eight) ... ok
test_whitespace_tolerated (test_game.TestParseMove.test_whitespace_tolerated) ... ok
test_zero_indexed_input_rejected (test_game.TestParseMove.test_zero_indexed_input_rejected) ... ok
test_draw_message (test_game.TestResultMessage.test_draw_message) ... ok
...
----------------------------------------------------------------------
Ran 38 tests in 0.016s

OK

[TOOL CALL]: bash(cd python_game && python3 -m unittest test_game 2>&1 | tail -4 && echo "--- files ---" && ls -l && echo "--- live game ---" && printf '5\n1\n9\n2\n7\n' | python3 game.py | tail -9)
[TOOL RESULT]: exit code 0
----------------------------------------------------------------------
Ran 38 tests in 0.014s

OK
--- files ---
total 40
...
---+---+---
 X | 8 | X
Player O, your move: 
Goodbye!

[MODEL]: Done. All **38 tests pass**.

## What I built

**`python_game/game.py`** — Terminal tic tac toe, with the logic deliberately separated from I/O so it's testable:

- **Pure logic:** `create_board`, `check_winner`, `winning_line`, `make_move`, `is_valid_move`, `available_moves`, `is_game_over`, `is_full`, `result_message`
- **I/O layer:** `parse_move` (validates and converts 1–9 input), `format_board` (renders the grid with cell numbers), `run_terminal_game` (interactive loop)
- **Bonus:** `single_player_game` for seeded, deterministic AI play

`make_move` is non-mutating (returns a new board) and raises `ValueError` on illegal moves; the loop rejects bad and already-taken input without losing the player's turn, and exits cleanly on Ctrl+D instead of crashing with `EOFError`.

**`python_game/test_game.py`** — 38 tests across 8 classes covering board setup, all 8 win lines, move validation, draw/win/end-state detection, input parsing, rendering, the interactive loop (via a scripted fake stdin), and randomized full games.

## Test-run history

It took **three rounds** to get green:

| Round | Result | What I found |
|---|---|---|
| 1 | 29/33 | 4 failures |
| 2 | 36/38 | EOF crash + harness bug |
| 3 | **38/38** | Clean |

Worth flagging that only 2 of the failures were real game bugs — I'd have "fixed" working code if I hadn't checked each one:

1. **`parse_move` ambiguity** (real bug) — it accepted both 1–9 *and* 0–8, so `"8"` was unresolvable. Removed the 0–8 path so it matches the board's numbering.
2. **`play_random_ai` nondeterminism** (real bug) — it used the unseeded global `random`, so seeded games didn't reproduce. Now takes an optional `Random` instance.
3. **Anti-diagonal test** (my bug) — my "winning" board had an `O` in the center, so there was no win at all. The test was wrong, not the game.
4. **Move-count assertion** (my bug) — I asserted games always take 9 moves, but a win can end a game in 5.

Two later failures were also mine: a `StringIO`-based test harness that didn't consume one line per `input()` call, and two hand-picked move sequences that didn't reach the outcome I'd asserted. I verified those sequences by replaying them through the game before writing them in, rather than guessing again.
````

This time the agent builds a complete project. It uses `bash` to create the folder, `write_file` for the code and tests and `bash` again to run the suite. It even picks Python's built in `unittest`, so nothing has to be installed.

The real breakthrough is what happens when something goes wrong. The first test run ends with four failures. The agent does not guess. It checks each failure, patches two real bugs in the game and two wrong expectations in its own tests, then reruns the suite. Then it goes a step further and plays the game through `bash` by piping moves into it. That run crashes when the input ends, so the agent fixes the crash and reruns until all 38 tests pass.

That is the leverage of a shell tool. We never wrote a debugger or a test helper but gave the model the environment it needed to solve its own problems.

