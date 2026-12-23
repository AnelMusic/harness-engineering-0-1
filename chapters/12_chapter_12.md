## Chapter 12: Hooks

The safety checks from chapter 5 are our first rule. They only care about bash, so they can stay inside `run_bash`.

Now say we want to do something before a tool call, like checking whether a write would destroy a file the model has never seen. Or after a tool call, like logging which skill the model just loaded. We would have to copy that code into every tool or squeeze it into the loop, right next to the todo reminder that already lives there. Every new rule would mean opening code that was written to do something else.

Ideally we would have a dedicated spot before and after every tool call where we can plug in our own code without touching the tools or the loop. That is exactly what hooks are.

A hook is just a Python function we tell the harness to call at a certain point, for example before every tool call. If it returns nothing, the loop carries on as usual.

We need three such points. PreToolUse runs right before a tool runs, so a hook there can block the call. PostToolUse runs right after a tool returned its result, so a hook there can only look at it. Stop runs when the model gives its final answer and the agent is about to finish. A hook there can check whether the work is really done, for example whether the task list still has open items. If it is not, the hook sends the model back to work.

> Claude Code configures hooks as shell commands in its settings files. Each one can name the tools it applies to through a matcher, every matching hook runs and an exit code can block the action. We keep ours as Python functions so everything stays in one file and take over two of its ideas, the matcher and the rule that every matching hook runs.

```mermaid
flowchart TD
    A[Call the model] --> B{finish_reason}
    B -->|tool_calls| P{{"PreToolUse: can say no"}}
    P -->|allowed| R[Run the tool]
    P -->|blocked| M[Append the result to messages]
    R --> Q{{"PostToolUse: can only watch"}}
    Q --> M
    M --> A
    B -->|stop| S{{"Stop: can send it back"}}
    S -->|back to work| A
    S -->|done| E([End the turn])
```

The complete script is `12_hooks_agent.py`. Everything below is the delta against `11_subagents_agent.py`, the tools, skills and sub agents carry over untouched.

The registry is one table. Each row holds an event, the tool the hook cares about and the hook itself. A decorator adds rows and `run_hooks` walks the table.

```python
# HOOKS
# Rules that hold for every tool call sit next to the loop and not inside the
# tools. Each hook is registered for one event and optionally for one tool,
# like the matcher in Claude Code's hook settings. Every matching hook runs.
# A hook that objects returns its reason and the loop receives all of them.
# PreToolUse objections block the call, Stop objections send the model back
# to work and PostToolUse hooks only watch
HOOK_TABLE = []


def on(event, tool="*"):
    """Decorator that registers a hook for one event, "*" matches every tool."""
    def register(function):
        HOOK_TABLE.append((event, tool, function))
        return function
    return register


def run_hooks(event, tool=None, **payload):
    """The tool name decides which hooks run, the payload is what they see.
    Returns the reasons of every hook that objects, an empty list means none did."""
    objections = []
    for hook_event, matcher, function in HOOK_TABLE:
        if hook_event == event and matcher in ("*", tool):
            reason = function(**payload)
            if reason:
                objections.append(reason)
    return objections
```

Notice that `run_hooks` asks every matching hook. Whatever a hook returns counts as its reason to object and the loop collects all of them, so if two hooks block the same call the model reads both reasons. The payload travels as keyword arguments, so every hook names exactly the fields it needs.

Our first rule fixes a real annoyance. `write_file` happily overwrites a file the model has never looked at. Whatever was in it is gone and the model does not even know what it destroyed. Claude Code refuses such a write in its Write tool until the file was read first, so we give our harness the same rule.

For that the harness has to remember which files the model has seen. A PostToolUse hook does it. It runs after `read_file` and after `write_file`, because a file the model wrote itself is a file it knows.

```python
# The paths of every file the model has seen in full, because it read the
# file or because it wrote the content itself
FILES_SEEN = set()


@on("PostToolUse", tool="read_file")
@on("PostToolUse", tool="write_file")
def remember_file(arguments, result):
    """Only a call that succeeded counts, an error showed the model nothing."""
    full_path = workspace_path(arguments.get("path", ""))
    if full_path and not result.startswith("[Error]"):
        FILES_SEEN.add(full_path)
```

The PreToolUse hook then checks every write against that set. A new file always passes, an existing one only once the model has seen it.

```python
@on("PreToolUse", tool="write_file")
def read_before_overwrite(arguments):
    """Overwriting a file the model has never seen throws away content it does
    not know about. A new file is always allowed."""
    path = arguments.get("path", "")
    full_path = workspace_path(path)
    if full_path is None or not os.path.isfile(full_path) or full_path in FILES_SEEN:
        return None
    return f"[Error]: agent_workspace/{path} already exists and you have not read it yet. Read it with read_file first, then write the complete new content"
```

Notice that neither hook looks at the tool name. The matchers in the decorators already decide which tools they run for, so `remember_file` simply stacks two of them.

The next hook only watches. Every time the model loads a skill, it writes one line with the time and the skill name into a log inside the workspace. After a few sessions the log tells us which skills the model really uses and which ones only sit in the system prompt.

```python
SKILL_LOG = os.path.join(WORKSPACE_DIR, ".skills.log")


@on("PostToolUse", tool="load_skill")
def log_skill_use(arguments, result):
    """One line per loaded skill, so we can see later which skills the model really uses."""
    if result.startswith("[Error]"):
        return
    with open(SKILL_LOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {arguments.get('name', '')}\n")
```

The timestamp needs one more import.

```diff
 import subprocess
+import time
```

The last hook changes what the model does. A model that answers in plain text while its task list still has open items has usually lost track of it somewhere along the way. The hook answers with the list and sends the model back to work.

Note, a sub agent has no todo tool and no list, so the hook leaves it alone. The loop also tells the hook how many nudges it has already sent, because a model that cannot finish would otherwise be sent back forever.

```python
@on("Stop")
def finish_open_tasks(messages, tool_functions, nudges):
    """Only the main agent owns a task list, a sub agent has no todo tool and
    must be free to finish. The nudge count comes from the loop, so the hook
    stays a plain function of its payload."""
    if "todo" not in tool_functions or nudges >= STOP_NUDGES_MAX:
        return None
    if not has_unfinished_todos():
        return None
    return (
        "<harness_note>\nYou stopped, but your task list still has open items:\n"
        f"{render_todos()}\n"
        "Finish them, or update their status if they are already done.\n"
        "</harness_note>"
    )
```

The cap sits in the config next to the other constants.

```diff
 SKILLS_DIR = os.path.join(WORKDIR, "skills")
+# How often the Stop hook may send the model back to work in one conversation.
+# Without a cap a model that cannot finish its list would be sent back forever,
+# two nudges is a baseline chosen to illustrate the mechanism, not a finding
+STOP_NUDGES_MAX = 2
```

Now the loop has to run the hooks. Before a tool runs it asks the PreToolUse hooks and any objection takes the place of the tool result. PostToolUse runs on whatever produced the result.

```diff
-            tool_function = tool_functions.get(function_name)
-            if tool_function is None:
+            # The PreToolUse hooks run first, any objection replaces the tool result
+            objections = run_hooks("PreToolUse", tool=function_name, arguments=arguments)
+            tool_function = tool_functions.get(function_name)
+            if objections:
+                result = "\n".join(objections)
+                print(f"{indent}[HARNESS]: a hook blocked the call")
+            elif tool_function is None:
                 result = f"[Error]: the {function_name} tool is not available in this mode"
             else:
                 result = tool_function(**arguments)
+
+            # Observers see every result the model is about to receive, a blocked call included
+            run_hooks("PostToolUse", tool=function_name, arguments=arguments, result=result)
```

Stop sits where the loop used to end. The answer is stored and printed as before. Only then may the hooks refuse the exit and their reasons arrive as an ordinary user message.

```diff
+    stop_nudges = 0
     while True:
```

```diff
             messages.append({"role": "assistant", "content": answer})
+
+            # Stop hooks may refuse the exit, their reasons arrive as an ordinary
+            # user message and the loop continues
+            objections = run_hooks("Stop", messages=messages, tool_functions=tool_functions, nudges=stop_nudges)
+            if objections:
+                stop_nudges += 1
+                print(f"{indent}[HARNESS]: stop hook, the task list still has open items")
+                messages.append({"role": "user", "content": "\n".join(objections)})
+                continue
             return None
```

To see the hooks at work we put a `notes.txt` with three lines of meeting notes into `agent_workspace`, run `python 12_hooks_agent.py` and type the following.

*"Overwrite notes.txt with a short report on what the python_game folder contains"*

```text
[USER]: Overwrite notes.txt with a short report on what the python_game folder contains
[TOOL CALL]: load_skill(report-writing)
[TOOL CALL]: bash(ls -la python_game/ 2>&1; echo "---"; find python_game -type f 2>&1)
[TOOL CALL]: bash(cd python_game && echo "=== game.py ===" && cat game.py && echo "=== snake_game.py (head) ===" && head -60 snake_game.py)
[TOOL CALL]: bash(cd python_game && echo "=== test_game.py ===" && cat test_game.py && echo "=== test_snake_game.py (head) ===" && head -40 test_snake_game.py && echo "=== test counts ===" && grep -c "def test" test_game.py test_snake_game.py)
[TOOL CALL]: bash(cd python_game && grep -n "^def \|^    def \|^class " snake_game.py | head -60)
[TOOL CALL]: bash(cd python_game && python3 -m pytest -q 2>&1 | tail -20)
[TOOL CALL]: write_file(notes.txt)
[HARNESS]: a hook blocked the call
[TOOL CALL]: read_file(notes.txt)
[TOOL CALL]: write_file(notes.txt)
[MODEL]: Done. `notes.txt` now holds a report on `python_game`.

One thing to flag before you move on: the file you had in it was Monday's meeting notes, including two action items ("ask Sara about the API keys" and "the deploy script still points at staging"). Overwriting destroyed them, since nothing in the workspace backed them up. I've noted this in the report's Open points so it's not a silent loss, but if you still need those items, they'd have to be reconstructed from memory — I can't recover the original text.
[...]
```

The model loads the report writing skill, studies the folder and runs the tests. Its first `write_file` goes straight for `notes.txt` without opening it and our PreToolUse hook blocks it. The model reads the file, then writes and even warns us that the two action items in the old notes are gone.

The skill log has one line from this session.

```text
2026-12-23 20:07:09 report-writing
```

To try the Stop hook, give the agent a task with four or five steps and watch for the stop hook line. A diligent model never triggers it.

Our hooks are the simplest version that works. They run as trusted code inside our own process. Claude Code runs them as separate commands.

The read rule has gaps. Bash can still overwrite a file with a redirect and a file a sub agent read counts as seen for the main agent.

A hook can refuse a call but it cannot hurry one. When the model asks for a full test run or an install, every hook waits with the loop and so does the model.

