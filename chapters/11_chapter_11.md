## Chapter 11: Sub agents

I usually avoid multi agent setups whenever I can. In my experience they bring a whole set of new problems such as orchestration, handoffs, higher cost and runs that are hard to debug. To me that tradeoff is not worth it. Where sub agents do make sense though is when the main agent needs one specific answer or result that requires an agentic workflow of its own.

Let us see what the agent from chapter 10 does with such a question. We copy a small weather app of a dozen Python files from `examples/weather_cli` into `agent_workspace/weather_cli`, run `python 10_skills_agent.py` and ask where the retry limit is set. Here is the run, with the answer shortened.

```text
[USER]: In weather_cli there is a small Python project. Find where the retry limit for failed HTTP requests is set and tell me the file and line.
[TOOL CALL]: bash(find weather_cli -type f | head -50; echo ---; grep -rn -iE "retry|retries|max_attempt|attempt" weather_cli | head -30)
[TOOL CALL]: bash(sed -n '1,20p' weather_cli/weather_cli/config.py)
[MODEL]: Found it. The retry limit is defined in weather_cli/weather_cli/config.py, line 15, MAX_RETRIES = 3. [...]
```

The agent greps the whole project and prints the first twenty lines of `config.py`. That is 44 lines of output, roughly 450 tokens, which is not much because the project is tiny and grep hits the right file straight away. In a real codebase the files are much larger and the same question can hit dozens of them. Every file the agent reads to find the right one stays in the main conversation for the rest of the session. So how can the agent do all that reading without polluting its context window? Let someone else do the reading.

Think of a sub agent as a colleague you send to the archive. They dig through the boxes and come back with a note. You never see the boxes. Technically the agent invokes itself. The harness starts a second agent loop, hands it the task as its first message and lets it explore in a context window of its own. When the sub agent finishes, only its final answer travels back into the main conversation. A hundred kilobytes of exploration become one paragraph and the scaffolding is thrown away together with the window it lived in.

```mermaid
sequenceDiagram
    participant User
    participant Main as Main agent
    User->>Main: where is the retry limit set?
    create participant Sub as Sub agent
    Main->>Sub: delegate with a self contained task
    loop A fresh window of its own
        Sub->>Sub: read_file, bash, load_skill
    end
    destroy Sub
    Sub-->>Main: final answer only, as a tool result
    Main->>User: the answer, its window still clean
```

A sub agent runs the same loop with the same model, tools and registry, just without `delegate`, so it cannot spawn sub agents of its own. It also has no todo tool, since one small, self contained task leaves nothing to plan. The code lives in `11_subagents_agent.py`, which builds on `10_skills_agent.py`.

Because the loop now runs inside itself, it changes in two places. Every line the sub agent prints gets an indent, so on screen its work reads as nested inside the call that started it. The loop also keeps the final answer as the last message of the conversation, since `delegate` has no screen to read it from. An empty answer gets a placeholder because some providers reject an empty assistant message.

```diff
-def run_agent_loop(messages, tools, tool_functions):
+def run_agent_loop(messages, tools, tool_functions, indent=""):
     """One conversation round, keeps executing tool calls until the model answers in plain text.
-    Returns the plan when the model signals the switch through start_implementation, otherwise None."""
+    Returns the plan when the model signals the switch through start_implementation, otherwise None.
+    The indent marks the output of a sub agent, so its work reads as nested inside the call that started it."""
```

```diff
         if finish_reason != "tool_calls":
-            print(f"[MODEL]: {message.content}")
+            # The answer stays in the conversation. A human reads it on the
+            # screen, a caller of delegate reads it from the last message
+            answer = message.content or "(the model finished without an answer)"
+            print(f"{indent}[MODEL]: {answer}")
+            messages.append({"role": "assistant", "content": answer})
             return None
```

The tool call line also learns to show the start of a delegate prompt, so you can read what the main agent asked for.

```diff
             else:
-                detail = arguments.get("path") or arguments.get("command") or arguments.get("name") or arguments.get("plan", "")[:80]
-            print(f"[TOOL CALL]: {function_name}({detail})")
+                detail = arguments.get("path") or arguments.get("command") or arguments.get("name") or arguments.get("prompt", "")[:80] or arguments.get("plan", "")[:80]
+            print(f"{indent}[TOOL CALL]: {function_name}({detail})")
```

The tool takes one prompt and its description tells the model to delegate whenever only the result matters. It also warns that the sub agent has never seen this conversation, so the prompt must contain every path, name and detail it needs. A prompt like "find the function we talked about" gives it nothing to work with.

```python
# One self contained task in, only the final answer out. The description warns
# that the sub agent has not seen this conversation
DELEGATE_DEFINITION = {
    "type": "function",
    "function": {
        "name": "delegate",
        "description": "Hand a self contained task to a sub agent that works in a fresh window with the same tools and returns only its final answer. Use it when you need a result but not the reading and running that produces it, for example to find where something is defined across many files. The sub agent has not seen this conversation, so the prompt must contain everything it needs.",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "The complete task for the sub agent, with every path, name and detail it needs and exactly what its final answer should contain"},
            },
            "required": ["prompt"],
        },
    },
}
```

The sub agent gets the execution toolset minus `delegate` and `todo` and the main agent is the sub agent plus those two. Planning mode gets no delegation at all. A sub agent may write files and planning must not, so handing it one would open the very door chapter 6 closed.

```diff
-# The todo tool belongs to execution only, planning already produces
-# the plan, the todo list is how execution remembers it
+# Todo and delegation belong to execution only, a sub agent may write
+# which planning must not. The sub agent gets the execution toolset minus
+# delegate and todo, so it cannot spawn sub agents or overwrite the task list
 PLAN_TOOLS = [READ_FILE_DEFINITION, BASH_READONLY_DEFINITION, LOAD_SKILL_DEFINITION, START_IMPLEMENTATION_DEFINITION]
-RUN_TOOLS = [WRITE_FILE_DEFINITION, READ_FILE_DEFINITION, BASH_DEFINITION, TODO_DEFINITION, LOAD_SKILL_DEFINITION]
+SUBAGENT_TOOLS = [WRITE_FILE_DEFINITION, READ_FILE_DEFINITION, BASH_DEFINITION, LOAD_SKILL_DEFINITION]
+RUN_TOOLS = SUBAGENT_TOOLS + [TODO_DEFINITION, DELEGATE_DEFINITION]
```

The sub agent also needs to know what it is. Its prompt is the run prompt with one paragraph appended, so it inherits the skill list and every habit of the main agent without a second copy to maintain. Essentially, we need to inform the agent that nobody will answer its questions and that its last message is the only thing anyone will see.

```python
# The run prompt plus one paragraph, so the sub agent inherits the skill list
# and every habit of the main agent
SUBAGENT_SYSTEM_PROMPT = RUN_SYSTEM_PROMPT + """

You are a sub agent. Another agent gave you one task and cannot be asked questions, so decide sensible defaults yourself. Your conversation starts with that task and nothing else. Work with your tools until you can answer, then reply with the answer alone. Your final message is the only thing the other agent will ever see of your work, so put everything it asked for into it, paths and line numbers included and leave out how you found it."""
```

Each registry is the dispatch table for one kind of conversation, so the sub agent's registry lacks delegate just as its tool list does.

```python
# Three registries, one per kind of conversation, dispatch only ever finds tools the conversation allows
PLAN_TOOL_FUNCTIONS = {
    "read_file": read_file,
    "bash": bash_readonly,
    "load_skill": load_skill,
}

SUBAGENT_TOOL_FUNCTIONS = {
    "write_file": write_file,
    "read_file": read_file,
    "bash": bash,
    "load_skill": load_skill,
}
```

`delegate` builds a fresh conversation of two messages, runs the same loop on it with the sub agent's toolset and reads the last message back. Everything the sub agent read or ran dies with `sub_messages`. The harness line shows the trade, the tokens that stay behind next to the ones that come back.

```python
def delegate(prompt):
    """The harness invokes itself. The same loop runs a fresh conversation with the
    sub agent's toolset and only the final answer returns as a tool result."""
    sub_messages = [
        {"role": "system", "content": SUBAGENT_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    run_agent_loop(sub_messages, SUBAGENT_TOOLS, SUBAGENT_TOOL_FUNCTIONS, indent="    ")
    answer = sub_messages[-1]["content"]
    print(f"[HARNESS]: sub agent finished, ~{conversation_tokens(sub_messages)} tokens of work stay behind, ~{estimate_tokens(answer)} come back")
    return answer
```

The main agent's registry is then the sub agent's plus the two tools that belong to the main conversation.

```python
# The main agent is the sub agent plus the two tools that belong to the main conversation
RUN_TOOL_FUNCTIONS = {
    **SUBAGENT_TOOL_FUNCTIONS,
    "todo": todo,
    "delegate": delegate,
}
```

Time to see it work. With the same weather app in `agent_workspace/weather_cli`, run `python 11_subagents_agent.py` and type the following input. It asks for a sub agent explicitly, because for a project this small Qwen4 prefers to grep it on its own.

*"Use a sub agent to find where the HTTP request timeout is set in the weather_cli project and tell me the file and line."*

````text
[HARNESS]: ===== EXECUTION MODE, full toolset =====
[HARNESS]: type PLAN_ON to enter planning mode and PLAN_OFF to leave it.
[HARNESS]: 2 skills discovered, only their descriptions travel in the system prompt
[USER]: Use a sub agent to find where the HTTP request timeout is set in the weather_cli project and tell me the file and line.
[TOOL CALL]: delegate(Search the repository at <project>)
    [TOOL CALL]: bash(ls -R <project>/agent_workspace | head -50)
    [TOOL CALL]: bash(cd <project>/agent_workspace/weather_cli && grep -rn -i "timeout" . )
    [TOOL CALL]: bash(cd <project>/agent_workspace/weather_cli && sed -n 1,50p weather_cli/client.py && echo ---- && sed -n 1,20p weather_cli/config.py && echo ---- && grep -rn -iE "urlopen|httpx|urllib|requests\." . | grep -v test)
    [TOOL CALL]: bash(cd <project>/agent_workspace/weather_cli && grep -n "" weather_cli/client.py | sed -n '15,45p' && echo --- && grep -n "" weather_cli/cli.py | sed -n '14,30p')
    [MODEL]: I searched the workspace (`agent_workspace/weather_cli`, all `.py` files) for `timeout`, `TIMEOUT`, `urllib`, `httpx`, `requests.get`, and `urlopen`. The project uses `requests` (via a `requests.Session`) — no `httpx` or `urllib` calls — and there is a single HTTP timeout mechanism with a per-call override path. [...]
[HARNESS]: sub agent finished, ~2733 tokens of work stay behind, ~564 come back
[TOOL CALL]: bash(cd weather_cli && grep -rn "timeout\|TIMEOUT" --include=*.py . | head -20 && echo "---" && sed -n '10,14p' weather_cli/config.py && echo "---" && sed -n '29,36p' weather_cli/client.py)
[MODEL]: I verified the sub agent's findings against the code. The HTTP timeout lives in three connected places:
[...]
````

The main agent makes a single `delegate` call and writes the prompt itself. The tool call line shows its first 80 characters. Everything indented is the sub agent's work, a folder listing, a grep and two targeted reads in a window the main agent never sees. It even reports the `--timeout` flag in `cli.py`, which our question never mentioned. The harness line shows the trade. About 2700 tokens of work stay behind and about 560 come back. Before answering, the main agent checks the claim with one short grep of its own. That costs a few hundred tokens and catches a sub agent that got it wrong.

To try it yourself, copy a small project of your own into `agent_workspace` and ask the agent to use a sub agent to find where something is defined. If the answer comes back vague, read the prompt in the tool call line. Delegation fails at the handoff far more often than inside the sub agent.

>Claude Code goes a step further and ships specialized sub agents, such as a read only explorer for searching code or a planner. We keep a single general sub agent, since that is enough to show the idea.

Remember the safety checks from chapter 5? They still sit inside `run_bash`, so the same function that runs a command also decides whether it may run. In the next chapter we use them to introduce hooks, checks the harness runs around every tool call.

