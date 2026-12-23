## Chapter 6: Giving our agent a plan

So far our agent acts the moment it is told. Hand it a vague request and it commits to one reading, writes the files and only then shows us what it understood. By then a potential misunderstanding is already code on disk.

A planning phase would give us a cheap place to be wrong. Some people debate whether writing a plan first makes the model smarter. For us it does not matter. A plan lets us check whether the agent understood the task and correct its assumptions before it writes a single line of code.

Originally popularized by Claude Code, plan mode splits the work into two phases. The agent first researches and plans with read-only tools. Once we approve the plan, maybe after a few rounds of feedback, the agent executes it.

A mode is simply a set of tools that run through the same loop. Planning mode gets `read_file`, a read-only `bash` and a new `start_implementation` tool. Execution mode gets the full toolset from before.

To switch modes we can manually type `PLAN_ON` and `PLAN_OFF` or let the model handle it by calling `start_implementation` once we approve the plan.

```mermaid
stateDiagram-v2
    [*] --> Execution
    Execution --> Planning: PLAN_ON
    Planning --> Execution: PLAN_OFF
    Planning --> Execution: start_implementation, fresh conversation with PLAN.md
    note right of Planning: read_file, read-only bash, start_implementation
    note right of Execution: full toolset
```

`6_plan_mode_agent.py` builds on `5_bash_agent.py`. We walk through it in four steps, the two prompts, the read-only bash, the two toolsets and the way out of planning mode.

Each mode gets its own system prompt. The existing one keeps its text and only gets a new name.

```diff
-SYSTEM_PROMPT = f"""You are an AI coding assistant working inside {WORKDIR}/agent_workspace. Your tools already start there, so use relative paths.
+RUN_SYSTEM_PROMPT = f"""You are an AI coding assistant working inside {WORKDIR}/agent_workspace. Your tools already start there, so use relative paths.
 
 When a request needs something done on this machine, do it with your tools and then report what you did."""
```

Planning mode gets a dedicated prompt. Left alone, planning agents can get stuck asking about minor details like colors or window sizes. So the prompt instructs the model to bundle its questions into a single round, pick sensible defaults for the rest and list those defaults in the plan. Planning agents also tend to rush ahead and start building on their own, so the prompt forbids calling `start_implementation` before the user says so.

```python
PLAN_SYSTEM_PROMPT = f"""You are a planning agent working inside {WORKDIR}/agent_workspace. Your tools already start there, so use relative paths. You are in planning mode. Research the user's task with your read-only tools read_file and bash, then develop a concrete step by step plan. Ask clarifying questions at most once and only if the task is truly ambiguous, bundle every open point into that single round and decide sensible defaults for the rest, stating the defaults you chose in the plan. Do not ask another round of questions unless the user's answer creates a real contradiction, prefer deciding and presenting the plan. Do not attempt to create, modify or delete anything. Never call start_implementation on your own initiative. Present the plan, then wait for the user's reply. Only once the user clearly instructs you to start implementing, call start_implementation with the complete final plan, recognizing their intent from whatever wording they use. Never tell the user which words to type and never ask them to use specific phrases. Until then keep refining the plan whenever the user gives feedback."""
```

Next comes the read-only bash. We add a second definition, `BASH_READONLY_DEFINITION`, next to the existing `BASH_DEFINITION`. It keeps the name `bash` and the same schema. Only the descriptions change. They tell the model that anything which creates, modifies or deletes files is blocked.

```diff
-BASH_DEFINITION = {
+BASH_READONLY_DEFINITION = {
     "type": "function",
     "function": {
         "name": "bash",
-        "description": "Run a bash command inside the agent_workspace workspace and return its output",
+        "description": "Run a read-only bash command for research inside the agent_workspace workspace, anything that creates, modifies or deletes files is blocked",
         "parameters": {
             "type": "object",
             "properties": {
-                "command": {"type": "string", "description": "The bash command to execute"},
+                "command": {"type": "string", "description": "The read-only bash command to execute"},
```

The model might still ignore the description and try to create a file anyway. So we also block such commands in code. Our bash function becomes `run_bash` and gets a `readonly` flag. When the flag is on, every command is checked against a list of mutating patterns like `mkdir`, `rm` or `>`. If one matches, the command is blocked, just like with the destructive guard from chapter 5.

```python
# The planning mode guard, a second tripwire for everything that mutates the system.
# Like the first one it is a substring check, so it trades precision for simplicity
MUTATING_PATTERNS = [
    ">", "mkdir", "touch", "rm ", "mv ", "cp ", "rmdir",
    "sed -i", "chmod", "chown", "ln -s", "truncate",
    "pip install", "pip uninstall", "npm install", "git commit", "git push",
]
```

The new check sits right after the destructive guard. Everything below it is unchanged from chapter 5.

```diff
-def bash(command):
+def run_bash(command, readonly):
     lowered = command.lower()
     for pattern in DANGEROUS_PATTERNS:
         if pattern in lowered:
             return f"[Error]: the command was blocked by the safety guard, it contains the blacklisted pattern {pattern}"
 
+    if readonly:
+        for pattern in MUTATING_PATTERNS:
+            if pattern in lowered:
+                return f"[Error]: planning mode is read-only, the command was blocked because it contains {pattern}. Call start_implementation once the user instructs you to build"
+
     try:
```

Two small wrappers give each mode its own entry point.

```python
def bash(command):
    return run_bash(command, readonly=False)


def bash_readonly(command):
    return run_bash(command, readonly=True)
```

A new `start_implementation` tool allows the model to leave planning mode.

```python
START_IMPLEMENTATION_DEFINITION = {
    "type": "function",
    "function": {
        "name": "start_implementation",
        "description": "Call this only after the user has clearly instructed you to start implementing, never on your own initiative. Pass the complete final plan that will be executed.",
        "parameters": {
            "type": "object",
            "properties": {
                "plan": {"type": "string", "description": "The complete final plan that will be executed"},
            },
            "required": ["plan"],
        },
    },
}
```

The single tool list from chapter 5 then becomes one list per mode. The model only sees the tools of its current mode, so in planning mode `write_file` is not even part of the request.

```diff
-TOOLS = [WRITE_FILE_DEFINITION, READ_FILE_DEFINITION, BASH_DEFINITION]
+PLAN_TOOLS = [READ_FILE_DEFINITION, BASH_READONLY_DEFINITION, START_IMPLEMENTATION_DEFINITION]
+RUN_TOOLS = [WRITE_FILE_DEFINITION, READ_FILE_DEFINITION, BASH_DEFINITION]
```

The registry from chapter 3, which maps tool names to functions, splits the same way. The model always calls a tool named `bash`. In planning mode that name leads to `bash_readonly`, in execution mode to the normal `bash`. The planning registry also has no entry for `write_file`. If the model asks for it anyway, the lookup finds nothing and the model gets an error back.

```diff
-# The registry maps tool names to functions, the loop looks names up here instead of hardcoding them
-TOOL_FUNCTIONS = {
-    "write_file": write_file,
-    "read_file": read_file,
-    "bash": bash,
-}
+# Two registries, one per mode, dispatch only ever finds tools the mode allows
+PLAN_TOOL_FUNCTIONS = {
+    "read_file": read_file,
+    "bash": bash_readonly,
+}
+
+RUN_TOOL_FUNCTIONS = {
+    "write_file": write_file,
+    "read_file": read_file,
+    "bash": bash,
+}
```

That gives planning mode three layers of protection. The tool description asks the model to stay read-only, the separate toolsets hide the write tools and the pattern check blocks mutating commands. All three are cheap and enough for our guide. A proper permission system would require substantially more effort.

The last step wires the modes into the loop. Since both modes run the same loop with different tools, we turn the loop from chapter 5 into a function called `run_agent_loop` and pass the tools in. When the model calls `start_implementation`, the function stops and returns the plan. In every other case it returns `None`.

```python
def run_agent_loop(messages, tools, tool_functions):
    """One conversation round, keeps executing tool calls until the model answers in plain text.
    Returns the plan when the model signals the switch through start_implementation, otherwise None."""
    while True:
        # ... the model call and the finish branch as in chapter 5

        for tool_call in message.tool_calls:
            function_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            detail = arguments.get("path") or arguments.get("command") or arguments.get("plan", "")[:80]
            print(f"[TOOL CALL]: {function_name}({detail})")

            # MODE SWITCH
            # The way out of planning mode is a tool call, the model infers the user's intent
            # and the harness hands the plan to the main loop. No tool result is recorded,
            # execution starts with a fresh conversation anyway
            if function_name == "start_implementation":
                plan = arguments.get("plan", "").strip()
                print("[HARNESS]: the agent starts implementing the plan")
                print(f"\n{plan}\n")
                return plan or "Implement the plan we agreed on in planning mode."

            # Dispatch through the mode's registry, tools outside it are rejected
            tool_function = tool_functions.get(function_name)
            if tool_function is None:
                result = f"[Error]: the {function_name} tool is not available in this mode"
            else:
                result = tool_function(**arguments)

            # ... appending the tool result to messages is unchanged from chapter 5
```

The main loop handles the switching. When we type `PLAN_ON` or `PLAN_OFF`, `set_mode` swaps the system prompt and the conversation continues in the other mode. Everything else we type goes to `run_agent_loop` with the tools of the current mode.

```python
messages = [{"role": "system", "content": RUN_SYSTEM_PROMPT}]
mode = "run"


def set_mode(new_mode):
    """Swap the system prompt and announce the mode, the toolset follows the mode."""
    global mode
    mode = new_mode
    messages[0] = {"role": "system", "content": PLAN_SYSTEM_PROMPT if mode == "plan" else RUN_SYSTEM_PROMPT}
    if mode == "plan":
        print("[HARNESS]: ===== PLANNING MODE, read-only research tools =====")
    else:
        print("[HARNESS]: ===== EXECUTION MODE, full toolset =====")


while True:
    user_input = input("[USER]: ")
    command = user_input.strip().upper()

    if command == "PLAN_ON":
        if mode != "plan":
            set_mode("plan")
        continue
    if command == "PLAN_OFF":
        if mode != "run":
            set_mode("run")
        continue
    if command == "":
        continue

    messages.append({"role": "user", "content": user_input})
    tools = PLAN_TOOLS if mode == "plan" else RUN_TOOLS
    tool_functions = PLAN_TOOL_FUNCTIONS if mode == "plan" else RUN_TOOL_FUNCTIONS
    plan = run_agent_loop(messages, tools, tool_functions)
```

If `run_agent_loop` returns a plan, execution starts in a new conversation that holds only the plan. The harness also saves the plan to `PLAN.md`, so the agent can read it back later.

```python
    if plan:
        with open(os.path.join(WORKSPACE_DIR, "PLAN.md"), "w", encoding="utf-8") as f:
            f.write(plan)
        plan_note = "\n\nThe approved plan is persisted as PLAN.md inside the agent_workspace workspace. Use the read_file tool to read it back whenever you lose sight of the agreed steps."
        messages = [
            {"role": "system", "content": RUN_SYSTEM_PROMPT},
            {"role": "user", "content": plan + plan_note},
        ]
        set_mode("run")
        run_agent_loop(messages, RUN_TOOLS, RUN_TOOL_FUNCTIONS)
```

The loop also no longer prints tool results, since the `[TOOL CALL]` lines are enough to follow along. The model still gets every result in full.

A small CLI tool is a good first task. It has just enough open questions to make planning worthwhile. Run `python 6_plan_mode_agent.py`, type `PLAN_ON` and approve the plan in whatever words you like. A session might look like this. The longer parts of the plan are shortened.

````text
[HARNESS]: ===== EXECUTION MODE, full toolset =====
[HARNESS]: type PLAN_ON to enter planning mode and PLAN_OFF to leave it.
[USER]: PLAN_ON
[HARNESS]: ===== PLANNING MODE, read-only research tools =====
[USER]: Build me a command line todo app that stores tasks in a local file.
[TOOL CALL]: bash(pwd; ls -la; find . -type f -not -path '*/node_modules/*' -not -path '*/.git/*' | head -50)
[TOOL CALL]: bash(cat hello.py goodbye.py SAMPLE_INPUT_1.txt; echo ---; cat python_game/game.py; echo ---; head -30 python_game/test_game.py; python3 --version)
[MODEL]: I looked at the workspace: it's a small Python project (Python 3.12 available) with scripts using the `if __name__ == "__main__":` pattern and `unittest`-based tests (e.g. `python_game/`). I'll follow those conventions.

## Proposed Plan: CLI Todo App (Python)
...
Want me to go ahead, or adjust anything (e.g. different language, storage format, or command names)?
[USER]: Keep it simpler please. Only add, list and done, no delete, no edit and no env var.
[MODEL]: Got it — keeping it minimal. Here's the plan matching what I see in the repo (plain Python 3 stdlib, like `python_game/`):

## Plan: `todo.py` CLI todo app

**Defaults I chose** (no more questions):
- Python 3, standard library only (no dependencies)
- Tasks stored in `todos.json` in the current directory
- Single file `todo.py` at the workspace root, runnable via `python3 todo.py <command>`

**Three commands only:**
1. `python3 todo.py add "Buy milk"` — appends a task with an incrementing id, created timestamp, and `done: false`
2. `python3 todo.py list` — prints all tasks as `[id] ✓/✗ description` with a count summary (show incomplete and completed together)
3. `python3 todo.py done <id>` — marks a task as done; errors with a friendly message if the id doesn't exist

**Structure:**
- `TodoStore` class: `load()` / `save()` (JSON read/write), `add(description)`, `mark_done(id)`, `all_tasks()`
- If the file doesn't exist yet, start with an empty list (created on first `add`)
- Malformed JSON → clear error message instead of a traceback
- Small `main()` with `argparse` and an exit code of 1 on usage errors

**Tests:**
- `test_todo.py` with `unittest` (mirroring `python_game/test_game.py` style), using a temp file: add/list/done behavior, id auto-increment, done on missing id, and round-trip persistence

No delete, no edit, no env vars, no config. Reply with "go ahead" (or any adjustment) and I'll implement it.
[USER]: looks good, go for it
[TOOL CALL]: start_implementation(Build a minimal command line todo app in Python, matching the style of the exist)
[HARNESS]: the agent starts implementing the plan

Build a minimal command line todo app in Python, matching the style of the existing repo (plain stdlib, simple structure, unittest tests).
...

[HARNESS]: ===== EXECUTION MODE, full toolset =====
[TOOL CALL]: bash(find . -type f | head -50 && cat PLAN.md 2>/dev/null)
[TOOL CALL]: read_file(python_game/game.py)
[TOOL CALL]: read_file(python_game/test_game.py)
[TOOL CALL]: write_file(todo/todo.py)
[TOOL CALL]: write_file(todo/test_todo.py)
[TOOL CALL]: bash(python3 -m unittest discover todo -v 2>&1 | tail -8 && cd todo && python3 -m unittest test_todo 2>&1 | tail -3)
[TOOL CALL]: bash(cd todo && python3 - <<'EOF'
import re
...
EOF
python3 -m unittest discover todo 2>&1 | tail -3)
[TOOL CALL]: bash(mkdir -p /tmp/todo_smoke && cd /tmp/todo_smoke && rm -f tasks.json
S=<project>/agent_workspace/todo/todo.py
python3 $S add "buy milk"
python3 $S add "walk the dog"
python3 $S done 1
python3 $S list
echo "--- tasks.json ---"
cat tasks.json
echo "--- error cases ---"
python3 $S done 99; echo "exit=$?"
python3 $S done 1; echo "exit=$?"
python3 $S add ""; echo "exit=$?")
[MODEL]: Everything works. Here's a summary of what I did:

**Files created** (matching the repo's plain-stdlib style, mirroring `python_game/`):

1. **`todo/todo.py`** — the app:
   - `load_tasks(path)` / `save_tasks(tasks, path)` using `json` (missing/empty/corrupt file → empty list; nothing written until a change).
   - Task model: `{"id", "description", "done", "created_at"}` with `max(id)+1` incrementing via `add_task()`; `mark_done()` raises `ValueError` on unknown id or already-done.
   - `argparse` with `add`, `list`, `done` subcommands; `main(argv=None, path=DEFAULT_FILE)` is injectable for tests, exit codes 0/1, errors to stderr, runnable via `if __name__ == "__main__"`.

2. **`todo/test_todo.py`** — 15 unittest cases in the same pattern as `test_game.py` (temp-file fixtures, no third-party deps):
   - Missing/empty file loads as empty list; save/load round-trip (including verifying human-readable JSON on disk).
   - `add` gives sequential ids with `done=False`, persists, rejects empty/whitespace descriptions.
   - `done` flips the flag and persists; unknown id and double-done both raise.
   - `format_task`/`print_tasks` output verified via captured stdout (incl. empty-list message).
   - End-to-end `main()` flow: add → list → done → list, plus error exit codes.

**Verification:**
- `python3 -m unittest discover todo` → **15 tests, OK** (also passes running `test_todo` directly from `todo/`).
- Manual smoke run (add ×2, done, list): correct output (`Added task #1: buy milk`, `[x] #1 buy milk` / `[ ] #2 walk the dog`), readable `tasks.json` written, and all three error cases (unknown id, already done, empty description) exit with code 1 and a clear `Error: ...` message.

One small fix during testing: error tests capture stderr in addition to stdout, since error messages go to stderr by design.
````

In planning mode the agent first looks around with the read-only `bash` and finds the tic tac toe game from chapter 5. It sees nothing that needs clarifying, so it states the defaults it chose and presents the plan, just as `PLAN_SYSTEM_PROMPT` asks. We push back and ask for fewer commands. The model trims the plan and asks again.

Then we type "looks good, go for it". The model understands it as approval and calls `start_implementation` by itself. Only now does `write_file` show up, because planning mode never had it. The clean restart has a price. Everything the agent learned during research is gone. In the run above execution starts by listing the workspace again, printing `PLAN.md` and reading `game.py` and `test_game.py`. One fix would be to let the planning agent write its key findings into the plan. We skip that and accept the extra tokens.

Claude Code works in a similar way. Its planning mode is a restricted toolset and the exit is a tool call named `ExitPlanMode`. On top of that it adds things like approving the plan with a click and a real sandbox. Other agents like Manus hand planning to a sub agent with its own context window, which returns the finished plan as a single tool result. Claude Code, Manus and our harness all keep the back and forth of planning out of the execution context.

One problem remains. Nothing tracks which steps of the plan are already done. During execution tool outputs pile up turn after turn and the plan slides further up the context window. Rereading `PLAN.md` brings back the steps. Which of them are done, the model has to infer by itself. Keeping that progress in front of the model is what the next chapter is about.

