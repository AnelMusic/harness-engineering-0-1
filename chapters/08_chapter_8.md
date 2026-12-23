## Chapter 8: Compaction

So far every message stays in the conversation. File reads, test runs and rewrites of the same function are all resent to the API on every call. Ultimately, the agent gets slower, more expensive and at some point starts forgetting details.

Remember, a token window only says how much the API accepts. It says nothing about how well the model handles that much. NVIDIA's [RULER](https://arxiv.org/abs/2404.06654) shows most models working with much less context than advertised. Adobe's [NoLiMa](https://arxiv.org/abs/2502.05167) found that eleven of thirteen models claiming at least 128K context dropped to half their short context score or lower at 32K tokens. In my experience the issue starts at roughly 25-30 percent of the window, where the model misses details, repeats itself and potentially loses the thread.

The fix is called compaction. When the conversation crosses a threshold, the harness asks the model to summarize the old messages, swaps them for that summary and keeps the newest messages as they are. The newest messages hold the error or the test output the agent is reacting to right now, so they must survive word for word. The old ones matter mostly for what they established, such as decisions, files and open problems. A summary can carry that.

```mermaid
flowchart LR
    subgraph before [Before compaction]
        S1[System prompt]
        H[Old messages]
        R1[Newest 10 messages]
    end
    subgraph after [After compaction]
        S2[System prompt]
        SUM[Summary]
        R2[Newest 10 messages]
    end
    S1 -->|untouched| S2
    H -->|summarized| SUM
    R1 -->|word for word| R2
```

`8_compaction_agent.py` builds compaction in four steps. First the harness measures how big the conversation is. Then it decides where to cut and lets the model summarize everything before the cut. Finally, a check before every model call starts the compaction once the conversation is too big.

Compaction needs only three numbers, when to compact, how many of the newest messages to keep and how long the summary may get. The last one stops the summary from growing with every compaction. The trigger sits at about 15 percent of our 256K window, well before the point where trouble starts. These are baselines I picked to show the mechanism, so retune them for your needs.

```diff
 TODO_STALENESS_ROUNDS = 5
+# Compact at roughly 15 percent of the 256K window, retune it for your model
+COMPACTION_TRIGGER_TOKENS = 40_000
+# The newest messages survive compaction word for word
+RECENT_MESSAGES_KEPT = 10
+# Upper bound for the summary so it cannot grow with every compaction
+SUMMARY_MAX_TOKENS = 8_000
```

To measure the conversation, we could use the input size most providers report with every response. That number describes the last request, so it misses the model's reply and the tool results added since then. An exact count would need the model's tokenizer, which not every provider publishes. We keep it pragmatic and divide the character count by four. The estimate is rough but good enough for our purposes.

`message_content` turns a message into plain text. When the model calls a tool, the call sits in a separate field, `tool_calls`. The text of the message is often empty. So the function writes the call into the text, as a line like `[requested write_file with {...}]`. Now the count includes the call and the summarizer later sees which tool ran.

```python
# COMPACTION
# Summarize the old messages once the conversation grows too large


def estimate_tokens(text):
    """Roughly four characters per token, a stand-in for the provider's tokenizer."""
    return max(1, (len(text) + 3) // 4)


def message_content(message):
    """One readable string per message, with the requested tool calls folded in."""
    content = str(message.get("content") or "")
    for tool_call in message.get("tool_calls") or []:
        function = tool_call["function"]
        content += f"\n[requested {function['name']} with {function['arguments']}]"
    return content


def conversation_tokens(messages):
    """The estimated size of everything that would be sent on the next call."""
    return sum(estimate_tokens(message_content(message)) for message in messages)
```

Next comes the cut. It never touches the system prompt and never separates a tool result from the assistant message that requested it. If it would land on a tool result, it moves back until it doesn't.

`render_transcript` then turns everything before the cut into one text with the role in front of every message. That way the summarizer can tell the user, the model and the tools apart. Nothing is shortened yet. The text still holds every file and every test output. Making it short is the summarizer's job.

```python
def find_split_point(messages):
    """Where to cut between summary and tail. The cut never touches the system prompt
    and never separates a tool result from the assistant message that requested it."""
    split = max(1, len(messages) - RECENT_MESSAGES_KEPT)
    while split > 1 and messages[split]["role"] == "tool":
        split -= 1
    return split


def render_transcript(messages):
    """One readable transcript for the summarizer, every message prefixed with its role."""
    return "\n\n".join(f"{message['role']}: {message_content(message)}" for message in messages)
```

Deciding what matters is a language job, so we hand it to the model as one ordinary call without tools. All the judgment sits in the prompt. Long output and code bodies can go, because the agent can read them from the workspace again.

```python
COMPACTION_SYSTEM_PROMPT = """You compress the history of an AI coding agent into a summary that lets a fresh model continue the same task without missing a beat. Keep the task and its constraints, the decisions already made and why, the files that exist with their paths and purpose, the commands that ran with their outcome, the open problems and the next steps. Drop verbose tool output, code bodies, dead ends and anything a continuation can re-read from the workspace. If the material starts with an earlier summary, fold it into the new one so the result is a single summary, never a stack of them. Write dense factual prose, no commentary."""


def summarize_transcript(transcript):
    """One plain model call without tools that writes the summary."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
            {"role": "user", "content": f"<transcript>\n{transcript}\n</transcript>"},
        ],
        max_completion_tokens=SUMMARY_MAX_TOKENS,
        extra_body={"thinking": {"type": "disabled"}},
    )
    return response.choices[0].message.content
```

Finally we put the pieces together. Below the trigger `maybe_compact` does nothing. Above it, everything between the system prompt and the cut becomes one summary. The summary goes into a user message right behind the system prompt, tagged `<conversation_summary>` so the model knows the harness wrote it.

If only one message sits before the cut, it is usually the previous summary and summarizing it again buys nothing.

```python
def maybe_compact(messages):
    """Checked before every model call. Above the trigger everything except the
    system prompt and the newest messages becomes one summary."""
    used = conversation_tokens(messages)
    if used < COMPACTION_TRIGGER_TOKENS:
        return

    split = find_split_point(messages)
    if split <= 2:
        # A single message before the cut is usually the previous summary, so skip it
        return

    summary = summarize_transcript(render_transcript(messages[1:split]))
    print(f"[HARNESS]: compaction at ~{used} tokens, the last {RECENT_MESSAGES_KEPT} messages survive, the rest becomes a summary")
    summary_message = {"role": "user", "content": f"<conversation_summary>\n{summary}\n</conversation_summary>"}
    messages[:] = [messages[0], summary_message] + messages[split:]
```

The loop calls `maybe_compact` first. The helpers read messages with `.get`, which only works on plain dictionaries. So the assistant message is now stored as a dictionary too, with `exclude_unset=True` dropping the fields the provider never sent.

```diff
     while True:
+        # Measure the conversation first and compact it if it has grown too large
+        maybe_compact(messages)
+
         # ... the reminder trigger and the model call as in chapter 7
 
         # ... the finish reason check as in chapter 7
 
-        messages.append(message)
+        # Store the assistant message as a plain dict like every other message
+        messages.append(message.model_dump(exclude_unset=True))
```

To try it, lower the trigger to `COMPACTION_TRIGGER_TOKENS = 15_000` and run `python 8_compaction_agent.py`. Type `PLAN_ON` and give it a task with several concrete steps. In the run below the task is a small Python package with two modules, tests and a report. Long plans, repeated task lists and the scripts the agent wrote are trimmed to `[...]`.

````text
[HARNESS]: ===== EXECUTION MODE, full toolset =====
[HARNESS]: type PLAN_ON to enter planning mode and PLAN_OFF to leave it.
[USER]: PLAN_ON
[HARNESS]: ===== PLANNING MODE, read-only research tools =====
[USER]: Investigate the workspace first. Then build a small Python package called textstats with two modules, wordfreq.py for word frequency counting and readability.py for Flesch reading ease scoring, both with thorough docstrings and usage examples. Add pytest unit tests for both modules, run them and fix anything that fails. Read each file back once after writing it to check it. Finish with REPORT.md that documents the API in your own words.
[TOOL CALL]: bash(pwd && ls -la)
[TOOL CALL]: bash(find . -type f -not -path './.git/*' | head -50)
[TOOL CALL]: bash(cat PLAN.md; echo ---; cat SAMPLE_INPUT_1.txt; echo ---; cat SAMPLE_INPUT_2_SPANISH.txt; echo ---; cat hello.py goodbye.py)
[TOOL CALL]: bash(cat todo/todo.py; echo ===; cat todo/test_todo.py; echo ===; head -40 python_game/test_game.py)
[TOOL CALL]: bash(python3 --version; python3 -m pytest --version 2>&1 | head -3; ls snake_game; cat SAMPLE_INPUT_1.txt | od -c | head -3)
[TOOL CALL]: bash(head -30 snake_game/test_snake_game.py; echo ===; ls -a; cat .gitignore 2>/dev/null; git status 2>&1 | head -3)
[TOOL CALL]: bash(python3 --version; python3 -m pytest --version; ls snake_game python_game)
[TOOL CALL]: bash(head -30 snake_game/test_snake_game.py; echo ===; ls -a)
[MODEL]: I've explored the workspace. Here's what I found and my plan.
[...]
I won't touch any existing files. Shall I go ahead?
[USER]: The plan looks good, start implementing.
[TOOL CALL]: start_implementation(# textstats package — implementation plan)
[HARNESS]: the agent starts implementing the plan
[...]
[HARNESS]: ===== EXECUTION MODE, full toolset =====
[TOOL CALL]: read_file(PLAN.md)
[TOOL CALL]: bash(ls -la; python3 --version; which python3; ls SAMPLE_INPUT* 2>/dev/null)
[TOOL CALL]: bash(cat SAMPLE_INPUT_1.txt; echo "---"; cat SAMPLE_INPUT_2_SPANISH.txt; echo; python3 -m pip install pytest 2>&1 | tail -2)
[TOOL CALL]: todo(10 tasks)
[TOOL RESULT]: The task list is now
[~] 1. Install pytest in venv
[ ] 2. Write textstats/__init__.py
[ ] 3. Write textstats/wordfreq.py + sanity check
[ ] 4. Write textstats/readability.py + sanity check
[ ] 5. Write textstats/test_wordfreq.py
[ ] 6. Write textstats/test_readability.py
[ ] 7. Run pytest, fix failures
[ ] 8. Smoke test on SAMPLE_INPUT files
[ ] 9. Write REPORT.md
[ ] 10. Final pytest run + summary
0/10 tasks completed
[TOOL CALL]: bash(python3 -m pytest --version)
[TOOL CALL]: write_file(textstats/__init__.py)
[TOOL CALL]: write_file(textstats/wordfreq.py)
[TOOL CALL]: bash(cd <project>/agent_workspace && python3 - <<'EOF' [...])
[TOOL CALL]: bash(cd <project>/agent_workspace && python3 - <<'EOF' [...])
[HARNESS]: todo reminder appended
[TOOL CALL]: bash(cd <project>/agent_workspace && python3 - <<'EOF' [...])
[TOOL CALL]: write_file(textstats/readability.py)
[TOOL CALL]: bash(cd <project>/agent_workspace && python3 - <<'EOF' [...])
[TOOL CALL]: bash(cd <project>/agent_workspace && python3 - <<'EOF' [...])
[TOOL CALL]: write_file(textstats/test_wordfreq.py)
[HARNESS]: todo reminder appended
[TOOL CALL]: todo(10 tasks)
[TOOL RESULT]: The task list is now
[...]
5/10 tasks completed
[TOOL CALL]: write_file(textstats/test_readability.py)
[TOOL CALL]: bash(cd <project>/agent_workspace && python3 -m pytest textstats/ -v 2>&1 | tail -40)
[TOOL CALL]: bash(cd <project>/agent_workspace && python3 - <<'EOF' [...])
[TOOL CALL]: bash(cd <project>/agent_workspace && python3 - <<'EOF' [...])
[HARNESS]: compaction at ~15072 tokens, the last 10 messages survive, the rest becomes a summary
[TOOL CALL]: bash(cd <project>/agent_workspace && sed -n '40,70p' textstats/test_wordfreq.py)
[HARNESS]: todo reminder appended
[TOOL CALL]: bash(cd <project>/agent_workspace && python3 - <<'EOF' [...])
[TOOL CALL]: bash(cd <project>/agent_workspace && python3 -m pytest textstats/ -q 2>&1 | tail -5)
[TOOL CALL]: todo(10 tasks)
[TOOL RESULT]: The task list is now
[...]
7/10 tasks completed
[TOOL CALL]: bash(cd <project>/agent_workspace && python3 - <<'EOF' [...])
[TOOL CALL]: write_file(REPORT.md)
[TOOL CALL]: read_file(REPORT.md)
[TOOL CALL]: bash(cd <project>/agent_workspace && python3 -m pytest textstats -q 2>&1 | tail -3)
[TOOL CALL]: todo(10 tasks)
[TOOL RESULT]: The task list is now
[x] 1. Install pytest in venv (9.2.0 available)
[x] 2. Write textstats/__init__.py
[x] 3. Write textstats/wordfreq.py + sanity check
[x] 4. Write textstats/readability.py + sanity check
[x] 5. Write textstats/test_wordfreq.py
[x] 6. Write textstats/test_readability.py
[x] 7. Run pytest, fix failures
[x] 8. Smoke test on SAMPLE_INPUT files
[x] 9. Write REPORT.md
[x] 10. Final pytest run + summary
10/10 tasks completed
[MODEL]: The `textstats` package is complete and fully verified. ✅
[...]
````

Writing and checking file after file pushes the conversation over the trigger while the model fixes its first failing tests. The harness reports ~15072 tokens, summarizes the old messages and keeps the last 10. After that the model looks at one test file again, fixes it, runs the suite until it passes and marks the list `7/10`. Then it tries the package on the sample files, writes REPORT.md and finishes with `10/10`.

That works because nothing the task depends on lives only in the conversation. The plan sits in PLAN.md, the task list lives in the harness and the code is on disk.

A closer look at compaction reveals another shortcoming. Summarizing is lossy compaction. Whatever the summary leaves out is gone for good, such as an exact error message, a line number or the full output of a command. If the agent needs it later, it has to run the command again or guess. Manus therefore compacts losslessly first. Old tool results move into files and the conversation keeps only a short reference. If needed the agent can read the original back with one tool call. Only when that frees too little space does Manus summarize. That is what we build in the next chapter.

