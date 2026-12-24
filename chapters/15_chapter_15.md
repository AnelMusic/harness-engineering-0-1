## Chapter 15: Context management, round two

Our compaction from chapters 8 and 9 has one blind spot. It only cleans up results the model has already answered, so a fresh result enters the window whole, however big it is. In this chapter we close that gap and use the occasion to tighten our context management in a few more places.

You can feel this with two tools we use all the time. Point `read_file` at a two megabyte log and two megabytes arrive as one tool result. The next request either costs a fortune or fails outright. The shell is the other way in. Since chapter 5 the bash cap keeps its output small by cutting out the middle and that cut is final. If the one failing assertion sits in the middle of a test log, the model never sees it.

So how do we keep a result small without throwing anything away? Well, the harness already knows how to move a payload to disk, it just waits until the payload is old. The fix is to do the same right at the door. A result above a fixed budget is saved to `.context` in full and the conversation receives only its beginning, its end and a note saying where the rest lives.

```mermaid
flowchart TD
    A([New tool result]) --> B{"Larger than RESULT_INLINE_MAX_CHARS?"}
    B -->|no| C[Enters the conversation whole]
    B -->|yes| D["Saved in full to .context"]
    D --> E[Head and tail plus the path enter the conversation]
```

Reading part of a saved result needs a second change. `read_file` learns to return a range of lines, so the model can fetch exactly the part it needs. And since one round can bring several large results at once, the round gets a budget of its own.

The last piece is the gate itself. It decides on an estimate of four characters per token, which code, JSON and non English text easily break. It also ignores the system prompt and the tool definitions completely. Yet the provider tells us the exact size of every request it answers. From now on the gate starts from that number and only estimates what was added since.

The complete script is `15_context_budget_agent.py`. Its first new block is the configuration. The budget keeps the old bash cap of 8000 characters, so the model sees as much as before. A round may bring 24,000 characters in total and every result keeps at least a short preview.

```diff
 COMPACTION_TARGET_FRACTION = 0.75
+# A longer result enters as a preview, the full text goes to .context
+RESULT_INLINE_MAX_CHARS = 8_000
+# All results of one round share this budget, each keeps at least a short preview
+ROUND_INLINE_MAX_CHARS = 24_000
+PREVIEW_MIN_CHARS = 1_000
```

Since the budget now guards every result, the cap leaves `run_bash`. The shell returns everything and the budget decides what enters.

```diff
-# The guard, destructive patterns are blacklisted before anything executes
+# The guard, destructive patterns are blacklisted before anything executes.
+# The output is no longer capped here, the arrival budget in the loop keeps it small reversibly
 BASH_TIMEOUT = 180
-MAX_OUTPUT_CHARS = 8000
-HEAD_CHARS = 2000
-TAIL_CHARS = MAX_OUTPUT_CHARS - HEAD_CHARS
```

```diff
     output = completed.stdout + completed.stderr
-    if len(output) > MAX_OUTPUT_CHARS:
-        # The tail gets the larger share, errors and results live at the end
-        output = (
-            output[:HEAD_CHARS]
-            + f"\n... [{len(output) - MAX_OUTPUT_CHARS} characters omitted from the middle, first {HEAD_CHARS} and last {TAIL_CHARS} shown] ...\n"
-            + output[-TAIL_CHARS:]
-        )
     return f"exit code {completed.returncode}\n{output}"
```

Before the budget hands out previews, the stub from chapter 9 needs a small fix. It names the size of the payload it replaces, so a stub of a preview would name the preview's size. Every saved file now records its full size and the stub reads it from there.

```python
# The full size behind every saved file, so a stub that replaces a preview
# still names the size of the original and not of the preview
CONTEXT_FILE_TOKENS = {}
```

```diff
     with open(os.path.join(CONTEXT_DIR, filename), "w", encoding="utf-8") as f:
         f.write(text)
-    return os.path.join(CONTEXT_DIR_NAME, filename)
+    path = os.path.join(CONTEXT_DIR_NAME, filename)
+    CONTEXT_FILE_TOKENS[path] = estimate_tokens(text)
+    return path
 
 
-def result_stub(content, path):
-    """The replacement for a compacted tool result, its size and where the original lives."""
-    return f"{STUB_PREFIX}, ~{estimate_tokens(content)} tokens] Retrieve from {path} with read_file if needed"
+def result_stub(content, path):
+    """The replacement for a compacted tool result, its size and where the original lives."""
+    tokens = CONTEXT_FILE_TOKENS.get(path, estimate_tokens(content))
+    return f"{STUB_PREFIX}, ~{tokens} tokens] Retrieve from {path} with read_file if needed"
```

Then the budget itself.

```python
def admit_result(content, name, limit=RESULT_INLINE_MAX_CHARS):
    """The arrival budget. A result above the limit lands in .context in full and
    the conversation receives both ends plus the path, so nothing is cut for good."""
    if not isinstance(content, str) or len(content) <= limit:
        return content

    path = CONTEXT_FILE_BY_CONTENT.get(content)
    if path is None:
        path = save_context_file(content, name)
        CONTEXT_FILE_BY_CONTENT[content] = path

    # The tail gets the larger share, errors and results live at the end. The
    # marker names the lines in between, so the model can fetch exactly those
    head = content[:limit // 4]
    tail = content[-(limit - limit // 4):]
    first_omitted = head.count("\n") + 1
    last_omitted = len(content.splitlines()) - tail.count("\n")
    preview = (
        head
        + f"\n... [about lines {first_omitted} to {last_omitted} omitted. The full {len(content)} characters are saved at {path} inside the workspace, read any part with read_file and offset and limit] ...\n"
        + tail
    )
    # A later stub of this preview points at the full file, not at a copy of the preview
    CONTEXT_FILE_BY_CONTENT[preview] = path
    print(f"[HARNESS]: a result of {len(content)} characters exceeded the arrival budget, the full text is saved at {path}")
    return preview
```

A small result passes untouched. A large one is saved once and the conversation receives head, marker and tail. The tail gets three quarters of the space, because errors and results usually sit at the end. The marker names the lines in between and sends the model to `read_file` with a range.

The loop runs every tool result through the budget before the PostToolUse hooks, so every hook sees the size that really enters the window. It also keeps track of what the round has left.

```diff
+        round_left = ROUND_INLINE_MAX_CHARS
         for tool_call in message.tool_calls:
```

```diff
                 result = tool_function(**arguments)
 
+            # The arrival budget runs before anyone sees the result, so the hooks
+            # and the model both see the size that enters the window. A result
+            # gets its own limit or what the round has left, whichever is smaller
+            limit = max(PREVIEW_MIN_CHARS, min(RESULT_INLINE_MAX_CHARS, round_left))
+            result = admit_result(result, "tool-result", limit)
+            round_left -= len(result)
+
             # Observers see every result the model is about to receive, a blocked call included
```

Job outputs pass the same door. They arrive as user messages and the ladder never stubs those, so for them the budget is the only guard there is.

```diff
         print(f"[HARNESS]: {job_id} finished, its output joins the conversation")
+        # A job output is a user message the ladder never stubs, so the
+        # arrival budget is the only thing that keeps it small
+        output = admit_result(job_report(job_id), "job-output")
         messages.append({
             "role": "user",
-            "content": f"<job_finished>\n{job_report(job_id)}\n</job_finished>",
+            "content": f"<job_finished>\n{output}\n</job_finished>",
         })
```

The marker promises ranges, so `read_file` has to learn them. Without `offset` and `limit` it works as before. With them it returns only those lines and a header that says where they sit in the file.

```diff
-        "description": "Read the text content of a file at the given path inside the agent_workspace workspace",
+        "description": "Read the text content of a file at the given path inside the agent_workspace workspace. For a large file pass offset and limit to read only some of its lines",
         "parameters": {
             "type": "object",
             "properties": {
                 "path": {"type": "string", "description": "Path of the file to read"},
+                "offset": {"type": "integer", "description": "First line to read, counting from 1"},
+                "limit": {"type": "integer", "description": "How many lines to read"},
             },
```

```diff
-def read_file(path):
+def read_file(path, offset=None, limit=None):
     full_path = workspace_path(path)
     if full_path is None:
         return f"[Error]: the path {path} must stay inside the workspace"
     if not os.path.isfile(full_path):
         return f"[Error]: the file {path} does not exist"
     with open(full_path, "r", encoding="utf-8") as f:
-        return f.read()
+        content = f.read()
+    if offset is None and limit is None:
+        return content
+
+    # A range returns only those lines and says where they sit in the file
+    lines = content.splitlines(keepends=True)
+    start = max(1, offset or 1)
+    end = min(len(lines), start - 1 + (limit or len(lines)))
+    return f"[lines {start} to {end} of {len(lines)}]\n" + "".join(lines[start - 1:end])
```

Last comes the gate. `conversation_tokens` learns to start from a count the provider reported. It takes the number of tokens and how many messages that count covered, then estimates only the messages after them.

```diff
-def conversation_tokens(messages):
-    """The estimated size of everything that would be sent on the next call."""
-    return sum(estimate_tokens(message_content(message)) for message in messages)
+def conversation_tokens(messages, counted=(0, 0)):
+    """The size of the next request. counted holds the tokens the provider reported
+    for an earlier request and how many messages it covered, only the rest is estimated."""
+    tokens, covered = counted
+    return tokens + sum(estimate_tokens(message_content(message)) for message in messages[covered:])
```

`maybe_compact` passes the count on and now says whether it rewrote the conversation, because after a rewrite the old count no longer fits.

```diff
-def maybe_compact(messages):
+def maybe_compact(messages, counted=(0, 0)):
     """Checked before every model call. Above the trigger old tool results
     are compacted first, only if the conversation still sits above the target
-    does one summary of everything except the newest messages follow."""
-    used = conversation_tokens(messages)
+    does one summary of everything except the newest messages follow.
+    Returns True when the conversation was rewritten."""
+    used = conversation_tokens(messages, counted)
     if used < COMPACTION_TRIGGER_TOKENS:
-        return
+        return False
```

The two early returns further down become `return bool(freed)` and the summary path ends with `return True`.

The loop keeps the count as a local variable. Every conversation runs its own loop, sub agents included, so every conversation automatically keeps its own count.

```diff
     quiet_calls = 0
     stop_nudges = 0
+    # What the provider counted for the last request and how many messages it covered
+    counted = (0, 0)
     while True:
```

```diff
-        # Measure the conversation first and compact it if it has grown too large
-        maybe_compact(messages)
+        # Measure the conversation first and compact it if it has grown too large.
+        # A rewritten conversation no longer matches the provider's last count
+        if maybe_compact(messages, counted):
+            counted = (0, 0)
```

```diff
             extra_body={"thinking": {"type": "disabled"}},
         )
+        # The provider counted this request exactly, system prompt and tool
+        # definitions included, so the next gate starts from that number
+        counted = (response.usage.prompt_tokens, len(messages)) if response.usage else (0, 0)
```

Notice what the real count buys us. Between two calls only one round of new messages is estimated and the round budget caps that at 24,000 characters. So a request can no longer slip past the gate and overflow the window by surprise.

To see the door at work, we create a log with 20,000 lines in the workspace with `seq 1 20000 > big.log` and hide one error at line 12345 with `sed`. Then we start `python 15_context_budget_agent.py` in a fresh session.

```text
[USER]: Read big.log with read_file and tell me what the error line says and on which line it is.
[TOOL CALL]: read_file(big.log)
[HARNESS]: a result of 108904 characters exceeded the arrival budget, the full text is saved at .context/001-tool-result.txt
[TOOL CALL]: bash(grep -n -i -m 20 -E "error|fail|exception|fatal|critical" big.log | head -40)
[MODEL]: Found it. The file contains one error line:
[...]
```

Right after the read the harness steps in. Of the 108,904 characters the model receives about 8000, the rest waits in `.context`. Still the model finds the error with grep, although that line never entered the window. To try the range as well, ask in the same session for the five lines around the error.

Two gaps remain. Right after a compaction the gate falls back to the estimate until the next count arrives. And the content of a `write_file` call still enters without a budget, because the budget only guards what comes back.

All of this only helps within one session. Close the terminal and the agent forgets everything you taught it, like the test runner you prefer or the correction you gave it an hour ago. In the next chapter we give the agent a memory that lasts beyond a single session.

