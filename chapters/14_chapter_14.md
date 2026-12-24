## Chapter 14: Surgical edits

By now our agent plans, keeps a task list, compacts its memory, loads skills, hands work to sub agents, follows hooks and runs slow commands in the background. Before we go further, this is a good moment to fix something it does in almost every session and still does rather clumsily. It changes files.

So far the only way to change a file is `write_file`. To fix one line in a 400 line file the model has to send all 400 lines again. That costs tokens, it takes time and every line the model types a second time is a chance to drop or break something it never meant to touch. What we need is a more precise way to edit files.

With an edit tool the model sends only the path, the old text and the new text. The harness searches the file for exactly that old text, swaps it and sends back a diff of what changed.

You may wonder what happens if the old text shows up more than once. Then the harness cannot know which spot the model means, so it refuses and asks for a few more lines around it. If the text does not show up at all, the model has the wrong picture of the file and is told to look again. Claude Code's Edit tool follows the same rule.

The complete script is `14_edit_agent.py`. Its first new block is the definition of the tool.

```python
# Changing a file with write_file means sending all of it again. An edit sends
# only the spot that changes and what goes there instead
EDIT_FILE_DEFINITION = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": "Change an existing file inside the agent_workspace workspace by replacing one exact piece of text. old_text must match the file exactly and appear only once, so include a few surrounding lines when the text alone is not unique. Use this for every change to an existing file and write_file only for new files or complete rewrites.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path of the file to edit"},
                "old_text": {"type": "string", "description": "The exact text to replace, copied from the file"},
                "new_text": {"type": "string", "description": "The text that takes its place"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
}
```

*Note the last sentence of the description. It tells the model to edit existing files and keep `write_file` for new files or complete rewrites. Without it the model has no reason to prefer the new tool.*

The second block is the implementation. It needs `difflib` from the standard library, which turns two versions of a text into a diff.

```diff
+import difflib
 import json
 import os
```

```python
def edit_file(path, old_text, new_text):
    full_path = workspace_path(path)
    if full_path is None:
        return f"[Error]: the path {path} must stay inside the workspace"
    if not os.path.isfile(full_path):
        return f"[Error]: the file {path} does not exist, create it with write_file"
    with open(full_path, "r", encoding="utf-8") as f:
        content = f.read()

    # The text has to point at exactly one spot, otherwise the edit could land anywhere
    count = content.count(old_text) if old_text else 0
    if count == 0:
        return f"[Error]: old_text was not found in {path}. Copy it exactly from the file, including spaces and line breaks"
    if count > 1:
        return f"[Error]: old_text appears {count} times in {path}. Add a few surrounding lines until it appears only once"

    new_content = content.replace(old_text, new_text, 1)
    with open(full_path, "w", encoding="utf-8") as f:
        f.write(new_content)

    # The diff shows the model what really changed, one line of context is enough
    diff = difflib.unified_diff(content.splitlines(), new_content.splitlines(), f"a/{path}", f"b/{path}", n=1, lineterm="")
    return f"[edit_file tool output]: Edited agent_workspace/{path}\n" + "\n".join(diff)
```

Both errors are written for the model. Each one says what went wrong and what to do next, so a failed edit leads straight to a better second try. On success the tool returns a unified diff with one line of context. It costs a few dozen characters and shows the model what it changed.

> *The diff also works as a receipt. If the model meant a different spot, it sees that right away and can fix it in the next call.*

Sub agents get the tool as well, since they may already write files. Planning mode does not, because an edit is still a write.

```diff
-SUBAGENT_TOOLS = [WRITE_FILE_DEFINITION, READ_FILE_DEFINITION, BASH_DEFINITION, LOAD_SKILL_DEFINITION]
+SUBAGENT_TOOLS = [WRITE_FILE_DEFINITION, EDIT_FILE_DEFINITION, READ_FILE_DEFINITION, BASH_DEFINITION, LOAD_SKILL_DEFINITION]
```

```diff
 SUBAGENT_TOOL_FUNCTIONS = {
     "write_file": write_file,
+    "edit_file": edit_file,
```

Finally, the diff is worth seeing in the terminal too, just like the task list.

```diff
-            # The task list is the one tool result worth printing
-            if function_name == "todo":
+            # The task list and the diff of an edit are the tool results worth printing
+            if function_name in ("todo", "edit_file"):
```

To see it work, run `python 14_edit_agent.py` and ask for a small change in a big file.

```text
[USER]: Change the default board of the snake game in python_game/snake_game.py to 30 columns and 20 rows and make sure the tests still pass.
[TOOL CALL]: load_skill(python-testing)
[TOOL CALL]: read_file(python_game/snake_game.py)
[TOOL CALL]: bash(ls -la python_game/ && grep -rn "DEFAULT_BOARD\|width\|height" python_game/test_*.py 2>/dev/null | head -50)
[TOOL CALL]: bash(grep -n "SnakeGame()" python_game/test_snake_game.py; grep -n "default" python_game/test_snake_game.py)
[TOOL CALL]: bash(sed -n 300,330p python_game/test_snake_game.py)
[TOOL CALL]: bash(sed -n 18,40p python_game/test_snake_game.py)
[TOOL CALL]: edit_file(python_game/test_snake_game.py)
[TOOL RESULT]: [edit_file tool output]: Edited agent_workspace/python_game/test_snake_game.py
--- a/python_game/test_snake_game.py
+++ b/python_game/test_snake_game.py
@@ -26,2 +26,9 @@
         assert game.height == DEFAULT_BOARD_HEIGHT
+
+    def test_default_board_is_30_columns_by_20_rows(self):
+        """The default board should be 30 columns wide and 20 rows tall."""
+        game = SnakeGame()
+
+        assert game.width == 30
+        assert game.height == 20
 
[TOOL CALL]: bash(cd python_game && python -m pytest -q -k test_default_board_is_30_columns_by_20_rows 2>&1 | tail -5)
[TOOL CALL]: edit_file(python_game/snake_game.py)
[TOOL RESULT]: [edit_file tool output]: Edited agent_workspace/python_game/snake_game.py
--- a/python_game/snake_game.py
+++ b/python_game/snake_game.py
@@ -23,4 +23,4 @@
 
-DEFAULT_BOARD_WIDTH = 20
-DEFAULT_BOARD_HEIGHT = 15
+DEFAULT_BOARD_WIDTH = 30
+DEFAULT_BOARD_HEIGHT = 20
 
[TOOL CALL]: bash(cd python_game && python -m pytest -q 2>&1 | tail -3)
[MODEL]: Done. The default board in `python_game/snake_game.py` is now 30 columns wide and 20 rows tall:
[...]
```

We see that the model loads the testing skill, reads the file and checks how the tests use the board size. Then it makes two edits. The first adds a test that pins the new size, the second changes the two constants once that test has run. Each diff shows only the lines that changed. `snake_game.py` has 389 lines and about 12,500 characters, so with `write_file` the model would have sent all of them back just to change two numbers.

To try it yourself, ask for a change to a line that appears twice and watch the model add context after the first error.

The model now sends only what changes, but what comes back is still unbounded. The next chapter puts a door in front of the window that keeps large results small without losing a byte.

