## Chapter 2: The simplest assistant possible (with tools)

Think of a tool call as the model raising its hand. It cannot touch your machine, so it asks our program to run a function for it. That is the entire mechanism. All the model must do is generate a structured request naming a function and its arguments.

But how does the model know which functions exist? Well, it does not and we have to tell it. In [chapter 1](#chapter-1-the-simplest-assistant-possible) we passed `tools=None` on purpose to keep the model a pure text generator. It also accepts a list of tool definitions that describe the functions the model may ask for. Each tool definition has a name, a description of when to use it and a JSON schema for its parameters (see  [OpenAI function calling guide](https://developers.openai.com/api/docs/guides/function-calling?api-mode=responses)). 

To close the gap from chapter 1 we give the assistant a file writing tool. This is the first new block in `2_simplest_assistant_with_tools.py`.

```python
# TOOL DEFINITION
# The OpenAI format the provider pastes into the prompt as plain text
WRITE_FILE_DEFINITION = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Write text content to a file at the given path inside the agent_workspace workspace",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path of the file to write"},
                "content": {"type": "string", "description": "Text to write into the file"},
            },
            "required": ["path", "content"],
        },
    },
}

TOOLS = [WRITE_FILE_DEFINITION]
```

This definition is only the model facing half of the `write_file` tool. The other half is a Python function that runs when the model requests it. That is the second new block and it keeps every write inside `agent_workspace`.

```python
# TOOL IMPLEMENTATION
# The real Python function behind the definition, executed only on our machine
def write_file(path, content):
    workspace_dir = os.path.abspath(os.path.join(WORKDIR, "agent_workspace"))
    full_path = os.path.abspath(os.path.join(workspace_dir, path))
    if not full_path.startswith(workspace_dir + os.sep):
        return f"[Error]: the path {path} must stay inside the workspace"
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    with open(full_path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"[write_file tool output]: Wrote {len(content)} characters to agent_workspace/{path}"
```

You may wonder how a function ends up running on our machine if we only send these definitions to the model provider? Two things happen. First it serializes the schemas into the model's input context, in a format the model was fine tuned to recognize and emit calls in. Then it parses the generated text into structured parameters that our code can execute.

> *A consequence of this design is that tool definitions count towards the input tokens and the context window, which will matter once our tool list grows.*

When the model requests a tool call the finish_reason is `tool_calls` instead of `stop` and the message carries a dedicated tool_calls array, like so:

```json
{
    "finish_reason": "tool_calls",
    "message": {
        "role": "assistant",
        "content": null,
        "tool_calls": [
            {
                "id": "call_abc123",
                "type": "function",
                "function": {
                    "name": "write_file",
                    "arguments": "{\"path\": \"hello_world.py\", \"content\": \"print('Hello, World!')\"}"
                }
            }
        ]
    }
}
```

*Note that `arguments` arrives as a JSON string and not as a parsed object, so we run `json.loads` over it before using the values.*

Those two blocks are the whole story of the new script `2_simplest_assistant_with_tools.py`. Everything else is chapter 1 plus an `import json` at the top, a system prompt recast from plain assistant to coding assistant and `tools=TOOLS` in the model call. With `tool_choice="auto"` we leave it to the model to decide whether to answer in text or call a tool.

```diff
-SYSTEM_PROMPT = """You are a helpful AI assistant."""
+SYSTEM_PROMPT = f"""You are an AI coding assistant working inside {WORKDIR}/agent_workspace. Your tools already start there, so use relative paths.
+
+When a request needs something done on this machine, do it with your tools and then report what you did."""
```

The prompt names `agent_workspace` as the place the agent works in, since that is where the tools start. Without it the model believes it sits in the repository root and wanders through folders that are none of its business.

The tail of `RUN` now branches on the finish reason.

```python
# Call the model: A single pass, it may answer with text or request tool calls
response = client.chat.completions.create(
    model=MODEL,
    messages=[system_message, user_message],
    tools=TOOLS,
    tool_choice="auto",
    max_completion_tokens=MAX_TOKENS,
    extra_body={"thinking": {"type": "disabled"}},
)

message = response.choices[0].message
finish_reason = response.choices[0].finish_reason

# Execute the requested tool calls by checking the name explicitly, no loop and no report back
if finish_reason == "tool_calls":
    for tool_call in message.tool_calls:
        function_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)
        print(f"[TOOL CALL]: {function_name}({arguments['path']})")

        if function_name == "write_file":
            result = write_file(**arguments)
        else:
            result = f"[Error]: the {function_name} tool does not exist"
        print(f"[TOOL RESULT]: {result}")
else:
    # Extract the model's message
    print(f"[MODEL]: {message.content}")
```

Because one response can carry several calls, we loop over `message.tool_calls` and execute them one after the other. The model could, for example, decide to write several files at once.

Inside the loop we check whether the requested function name is `write_file` and only then run the tool. Unfortunately, every additional tool would add another `if` here. This laziness is deliberate and the next chapter replaces it with a better design.

Finally, the `else` branch covers a name we do not know, which can happen when the model hallucinates a function. Without it `result` would stay unassigned, which ends in a `NameError` on the first call and silently repeats the previous result on later ones. Once results go back to the model, that same error lets it correct itself.

The same request as in chapter 1 now ends differently. The model does not answer with raw text but emits a tool call and our harness executes it.

```text
[USER INPUT]: Create a hello world python script for me
[TOOL CALL]: write_file(hello.py)
[TOOL RESULT]: [write_file tool output]: Wrote 146 characters to agent_workspace/hello.py
```

Afterwards the filetree shows that something actually happened on the machine.

```text
agent_workspace
└── hello.py
```

