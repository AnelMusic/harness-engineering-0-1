## Chapter 9: Reversible compaction

Chapter 8 ended with the shortcomings of lossy compaction, i.e. summarization. You can imagine that this gets worse with every round because each compaction folds the previous summary into a new one and a little more gets lost each time. But what actually fills the window? It's mostly tool results, such as file contents, command output or test logs. They can move out of the conversation into files and the model reads them back when it needs an exact number or error line. In effect the file system becomes an extended context window. This is known as context offloading.

The way this works is that the harness takes an old tool result, for example six thousand characters of test output, writes it into a file and replaces the message with a short stub. On the left is a test run before compaction. On the right are the same call and result after it.

```mermaid
flowchart LR
    subgraph before [Before compaction]
        direction TB
        B1["Tool call<br/>bash(python -m pytest tests/ -v)"]
        B2["Tool result<br/>exit code 1<br/>===== test session starts =====<br/>... 22 more test lines ...<br/>FAILED test_punctuation<br/>... the rest of the traceback ...<br/>1 failed, 23 passed in 0.31s"]
        B1 ~~~ B2
    end
    subgraph after [After compaction]
        direction TB
        A1["Tool call<br/>bash(python -m pytest tests/ -v)"]
        A2["Tool result<br/>[compacted tool result, ~1503 tokens]<br/>Retrieve from .context/004-tool-result.txt<br/>with read_file if needed"]
        A1 ~~~ A2
    end
    before -->|compaction| after
```

The stub says how large the original was and where it lives. Most of the time that is enough. A stub could also carry the key findings of the result as a few bullet points, such as the name of the failing test. That would cost an extra model call per compaction, so we leave it out of this guide.

Speaking of costs, stubs need no model call and lose nothing, so `maybe_compact`, the check from chapter 8, now tries them first. With every pass there is less to replace, because old results are already stubs and only the working set remains. Sooner or later the stubs no longer free enough space and the summarizer has to step in. That happens when they cannot bring the conversation below 75 percent of the trigger. I picked 75 as a starting point. Set it higher and the stubs get more chances before the summary runs, set it lower and the summary runs sooner. You could spend a lot of time tuning this one number alone.

```mermaid
flowchart TD
    A([Before every model call]) --> B{"Above COMPACTION_TRIGGER_TOKENS?"}
    B -->|no| Z([Call the model])
    B -->|yes| C["Swap old tool results for stubs, originals saved to .context"]
    C --> D{"Below 75 percent of the trigger?"}
    D -->|yes| Z
    D -->|no| E[Save the raw transcript to disk]
    E --> F[Summarize all but the newest messages]
    F --> Z
```

`9_compaction_agent_recoverable_file_system.py` extends the compaction from chapter 8 with file references.

We start with the configuration, one import to number the saved files and four constants that set the policy. The originals go into `.context` inside the workspace, which a new session overwrites like PLAN.md. `MIN_RESULT_CHARS` keeps results under 400 characters, because the stub itself takes roughly 100 and replacing them would barely save anything. `RECENT_RESULTS_KEPT` keeps the three newest results too. A coding agent usually acts on the last few things it saw, such as the file it just read and the test it just ran, so those stay in full. `COMPACTION_TARGET_FRACTION` is the 75 percent from above.

```diff
+import itertools
 import json
 import os
 import subprocess
```

```diff
 # Upper bound for the summary so it cannot grow with every compaction
 SUMMARY_MAX_TOKENS = 8_000
+# Compacted tool results are saved here, a new session overwrites the folder
+CONTEXT_DIR_NAME = ".context"
+MIN_RESULT_CHARS = 400
+RECENT_RESULTS_KEPT = 3
+# The summarizer runs if compaction stays above this share of the trigger
+COMPACTION_TARGET_FRACTION = 0.75
```

Next come two helpers that move a tool result into a file and build its stub. `save_context_file` writes the original into `.context` and returns its path relative to the workspace. The folder sits inside the workspace on purpose, because read_file only opens files there. `result_stub` puts the size and the path together with the hint to load the file with read_file. So the model finds out how to get the original back right where it needs it.

```python
CONTEXT_DIR = os.path.join(WORKSPACE_DIR, CONTEXT_DIR_NAME)
STUB_PREFIX = "[compacted tool result"

# Names only need to be unique inside the session, a new session overwrites the directory
context_file_counter = itertools.count(1)

# A payload that comes back through read_file points at its original file, not a copy
CONTEXT_FILE_BY_CONTENT = {}


def save_context_file(text, name):
    """Persist one payload into .context and return its workspace relative path."""
    os.makedirs(CONTEXT_DIR, exist_ok=True)
    filename = f"{next(context_file_counter):03d}-{name}.txt"
    with open(os.path.join(CONTEXT_DIR, filename), "w", encoding="utf-8") as f:
        f.write(text)
    return os.path.join(CONTEXT_DIR_NAME, filename)


def result_stub(content, path):
    """The replacement for a compacted tool result, its size and where the original lives."""
    return f"{STUB_PREFIX}, ~{estimate_tokens(content)} tokens] Retrieve from {path} with read_file if needed"
```

Now the function that does the swapping. It simply walks the conversation and replaces old tool results with their stubs. Besides the three newest results and those under 400 characters, it skips results the model has not answered yet and results that are already stubs. If the model reads a stubbed file back, the new stub points at the file we already saved, so no second copy is made. It returns how much space it freed, the size of the payload minus the stub.

```python
def compact_tool_results(messages):
    """The lossless tier. Tool results and write_file contents outside the working
    set move to disk and keep only a stub, unanswered and the newest results stay
    verbatim. Returns the estimated tokens freed, edited in place."""
    tool_positions = [
        index for index, message in enumerate(messages)
        if message["role"] == "tool"
    ]
    if not tool_positions:
        return 0

    last_assistant = max(
        (index for index, message in enumerate(messages) if message["role"] == "assistant"),
        default=-1,
    )
    protected = set(tool_positions[-RECENT_RESULTS_KEPT:])

    freed_chars = 0
    for index in tool_positions:
        # A result behind the last assistant message is still unanswered
        answered = index < last_assistant
        if not answered or index in protected:
            continue
        content = messages[index].get("content")
        if not isinstance(content, str) or len(content) < MIN_RESULT_CHARS:
            continue
        if content.startswith(STUB_PREFIX):
            continue

        path = CONTEXT_FILE_BY_CONTENT.get(content)
        if path is None:
            path = save_context_file(content, "tool-result")
            CONTEXT_FILE_BY_CONTENT[content] = path
        stub = result_stub(content, path)
        freed_chars += len(content) - len(stub)
        messages[index]["content"] = stub

    return max(0, freed_chars) // 4
```

One payload sits somewhere else. When the model writes a file, the whole content travels in the arguments of its write_file call. So it belongs to the assistant message and the tool result only says `Wrote 9012 characters to synthesis.md`. The same rules apply there. Old calls keep their path, the content moves to `.context` and a short note takes its place. We save a copy because the model may change the file later.

```python
WRITE_STUB_PREFIX = "[compacted file content"


def content_stub(content, path):
    """The replacement for the content of an old write_file call."""
    return f"{WRITE_STUB_PREFIX}, ~{estimate_tokens(content)} tokens] Retrieve from {path} with read_file if needed"
```

The loop for it sits at the end of `compact_tool_results`. A call keeps its full content as long as its result is protected.

```diff
         messages[index]["content"] = stub
 
+    # A write_file call carries the whole file in its arguments. Old calls keep
+    # a short note instead and the content moves to .context like a tool result
+    kept_ids = {
+        messages[index].get("tool_call_id")
+        for index in tool_positions
+        if index in protected or index > last_assistant
+    }
+    for message in messages:
+        for tool_call in message.get("tool_calls") or []:
+            function = tool_call["function"]
+            if function["name"] != "write_file" or tool_call["id"] in kept_ids:
+                continue
+            try:
+                arguments = json.loads(function["arguments"] or "{}")
+            except json.JSONDecodeError:
+                continue
+            content = arguments.get("content")
+            if not isinstance(content, str) or len(content) < MIN_RESULT_CHARS:
+                continue
+            if content.startswith(WRITE_STUB_PREFIX):
+                continue
+
+            path = CONTEXT_FILE_BY_CONTENT.get(content)
+            if path is None:
+                path = save_context_file(content, "file-content")
+                CONTEXT_FILE_BY_CONTENT[content] = path
+            arguments["content"] = content_stub(content, path)
+            new_arguments = json.dumps(arguments)
+            freed_chars += len(function["arguments"]) - len(new_arguments)
+            function["arguments"] = new_arguments
+
     return max(0, freed_chars) // 4
```

One risk comes with it. Models copy patterns from their own history, so a conversation full of placeholder contents could tempt the model to write such a placeholder into a real file. The clearly marked note makes that unlikely. It is still worth watching for.

The summary also leaves a trail. Its message gains a footer listing every transcript written so far, oldest first, so the first transcript stays reachable after the second and third compaction. The harness remembers every path in `TRANSCRIPT_PATHS` and writes the full list under each new summary.

```python
# Every raw transcript written so far, oldest first, the summary footer lists them
TRANSCRIPT_PATHS = []

SUMMARY_FOOTER = "\n\nRaw transcripts behind this summary, oldest first, saved inside the workspace. Read one back with the read_file tool if you need the original detail.\n"
```

Finally `maybe_compact` puts it all together as in the flowchart above. Since the raw head goes to disk before the summarizer sees it, even the source of a summary stays one read_file call away.

```python
def maybe_compact(messages):
    """Checked before every model call. Above the trigger old tool results
    are compacted first, only if the conversation still sits above the target
    does one summary of everything except the newest messages follow."""
    used = conversation_tokens(messages)
    if used < COMPACTION_TRIGGER_TOKENS:
        return

    freed = compact_tool_results(messages)
    if freed:
        print(f"[HARNESS]: reversible compaction, ~{freed} tokens of tool results moved to {CONTEXT_DIR_NAME}, the stubs name the files")
        used = conversation_tokens(messages)
    if used < COMPACTION_TRIGGER_TOKENS * COMPACTION_TARGET_FRACTION:
        return

    split = find_split_point(messages)
    if split <= 2:
        # A single message before the cut is usually the previous summary, so skip it
        return

    # The raw head lands on disk first, so what the summary loses stays one
    # read_file call away. The footer lists every transcript written so far
    transcript = render_transcript(messages[1:split])
    TRANSCRIPT_PATHS.append(save_context_file(transcript, "transcript"))
    summary = summarize_transcript(transcript)
    paths = "\n".join(f"- {path}" for path in TRANSCRIPT_PATHS)
    print(f"[HARNESS]: summarization at ~{used} tokens, compacting tool results no longer frees enough, the last {RECENT_MESSAGES_KEPT} messages survive, the rest becomes a summary with the raw transcript on disk")
    summary_message = {"role": "user", "content": f"<conversation_summary>\n{summary}{SUMMARY_FOOTER}{paths}\n</conversation_summary>"}
    messages[:] = [messages[0], summary_message] + messages[split:]
```

When execution starts a fresh conversation, the list of transcripts is cleared together with the task list, so a new task never sees the transcripts of an old one.

```diff
-        # The old task list belonged to the previous task, execution begins blank
+        # The old task list and transcripts belong to the previous task,
+        # execution begins blank
         TODO_ITEMS.clear()
+        TRANSCRIPT_PATHS.clear()
```

The following is a real run of `9_compaction_agent_recoverable_file_system.py` with `COMPACTION_TRIGGER_TOKENS = 10_000`. The workspace holds eight notes files of roughly six kilobytes each, which you find in `examples/notes`. Copy them into `agent_workspace` to repeat the run. The work is read heavy and the run ends with the recovery move that makes the design reversible.

````text
[HARNESS]: ===== EXECUTION MODE, full toolset =====
[HARNESS]: type PLAN_ON to enter planning mode and PLAN_OFF to leave it.
[USER]: Read all eight notes files in the workspace, notes_01.txt through notes_08.txt. Then write synthesis.md that combines the key findings across all of them, organized by theme, quoting exact numbers where the documents state them. Read every file before you write anything.
[TOOL CALL]: read_file(notes_01.txt)
[TOOL CALL]: read_file(notes_02.txt)
[TOOL CALL]: read_file(notes_03.txt)
[TOOL CALL]: read_file(notes_04.txt)
[TOOL CALL]: read_file(notes_05.txt)
[TOOL CALL]: read_file(notes_06.txt)
[TOOL CALL]: read_file(notes_07.txt)
[TOOL CALL]: read_file(notes_08.txt)
[TOOL CALL]: write_file(synthesis.md)
[HARNESS]: reversible compaction, ~8973 tokens of tool results moved to .context, the stubs name the files
[MODEL]: I read all eight files (notes_01.txt through notes_08.txt) before writing anything, then created **synthesis.md** in the workspace. Here's what it contains:

**Structure:** The synthesis opens with eight theme sections — one per source document — followed by a cross-document analysis.

**Per-document sections** capture the key findings with exact figures, for example:
- **Finance (notes_01):** Q3 revenue €4.2M (up from €3.6M), 71% gross margin, 9.8M cash ≈ 26 months of runway, DSO rising 38→47 days
- **Cloud costs (notes_02):** €142k/month spend, 18% over budget, failover test 14 min vs 10 min RTO
- **Retention (notes_03):** 89% gross / 112% net revenue retention, churn reason "missing integrations" at 41%
- **Competition (notes_04):** competitor at €29/seat vs our €35, win rate 48%→39%
- **Roadmap (notes_05):** 46 engineer-week Q4 capacity, PDF export top request with 214 votes
- **Security (notes_06):** 14 of 93 controls lacking evidence, 81% training completion
- **People (notes_07):** headcount 64 vs plan of 72, 9% attrition, 52-day time to hire
- **Customer interviews (notes_08):** 19 of 23 cite slow reports as their top frustration

**Cross-document themes** tie them together: report performance is the #1 customer pain point (corroborated across three files), integrations drive both churn risk and roadmap decisions, cost pressure vs. growth targets, the competitive pricing squeeze, certification gating enterprise deals, and delivery risk concentrated in a few people and teams.

One caveat worth noting: the source notes are padded with repetitive boilerplate sentences (e.g., "the numbers are preliminary," "revisit in four weeks"), so the synthesis quotes only the substantive, numbered findings plus a note on the shared meeting cadence.
[USER]: What exact figure does notes_01.txt give for quarterly recurring revenue in Q3? Quote the exact sentence.
[TOOL CALL]: read_file(.context/001-tool-result.txt)
[MODEL]: The figure is **4.2 million euros**. The exact sentence from notes_01.txt is:

> "Quarterly recurring revenue closed at 4.2 million euros in Q3, up from 3.6 million euros in Q2."

This matches the figure I quoted in synthesis.md.
````

The first reversible line lands right after the write. Six old tool results leave the conversation for `.context` and ~8973 tokens are freed, which brings it below 75 percent of the trigger, so no summarizer runs.

After that, the content of notes_01.txt is no longer in the window. Asked for its exact sentence, the model follows the stub. It reads `.context/001-tool-result.txt`, the copy the harness saved, and quotes the original word for word. Here the notes file still exists, so a fresh read would have worked too. The copy matters when there is no original to go back to, like the output of a command.

To try it yourself, set the trigger to 10_000, put several substantial text files in the workspace and ask the agent to read all of them before writing a synthesis. When the reversible line appears ask a question only the earliest file can answer, then list `agent_workspace/.context`. Those files are the payloads the conversation no longer carries and the agent can still use them.

Note that every rewrite breaks the prompt cache. The provider can only reuse the part of a request that is identical to the previous one, so changing an old message means paying for everything after it again, in cost (usually 10x) and in latency. Every agent should be carefully designed with this in mind.

The Manus agent gives its summaries a fixed schema, which is meant to steer even an open ended task like summarization. We keep ours as prose so the mechanism stays readable.

Time for a quick recap. Chapter 8 shrank old history into a summary and chapter 9 made most of that shrinking reversible. The window now stays small and everything that left it is one read_file call away. The plan lives in PLAN.md, the progress in the task list, the work on disk and the old payloads in `.context`.

The graph below shows how the two tiers play out over a whole session. Every time the conversation reaches the trigger, compaction swaps old tool results for stubs. The first drops land below 75 percent, each a little higher than the last, because the stubs, the model's own messages and the newest results stay. Once compaction alone stays above 75 percent, the summarizer runs right after and the cycle starts over.

![Context size over a session, compaction at every trigger and a summary once compaction stays above 75 percent](../images/compaction_sawtooth.svg)

All of this works on the conversation. The system prompt at the top of every request stays as it is, with every tool definition pasted into it. The more the agent should know, the bigger it gets and every call pays for all of it. The next chapter stops carrying knowledge the task does not need.


