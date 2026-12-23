## Chapter 4: The agent loop

Our assistant can now read and write files, yet it still cannot finish a relatively simple translation task. It reads the file, prints the content to our terminal and quits because we never fed the tool result back to the model. We fix this by no longer treating the model call as a single event and making it one step in a repeating cycle.

Concretely, our `RUN` part moves into a `while` loop. While `finish_reason` is `"tool_calls"` we run the requested tools, append their results to the message history and call the model again with the full history, so it can finally see what its actions produced. On `"stop"` we print the final answer and exit.

```mermaid
flowchart TD
    U([User request]) --> A[Call the model with messages]
    A --> B{finish_reason}
    B -->|tool_calls| C[Run the requested tools]
    C --> D[Append the results to messages]
    D --> A
    B -->|stop| E([Print the answer and exit])
```

Keep in mind that the model still forgets everything the moment a call ends, so our `messages` list acts as its memory which we resend on every iteration.

`4_simplest_agent_loop.py` adds the loop on top of the tools and the registry we already have. Only the `RUN` block changes. The tool blocks stay byte for byte the same, which is the promise of the registry paying off for the first time. The two one off messages become a growing `messages` list and the single model call becomes a `while True` loop.

```python
# RUN
# Prepare the workspace and read the user's request
create_workspace()
input_query = input("[USER INPUT]: ")

# The conversation is a growing list, it is the agent's only memory
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": input_query},
]

# The agent loop: keep calling the model as long as it requests tool calls
while True:
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        max_completion_tokens=MAX_TOKENS,
        extra_body={"thinking": {"type": "disabled"}},
    )

    message = response.choices[0].message
    finish_reason = response.choices[0].finish_reason

    # Breaking condition: anything that is not tool_calls means the task is done
    if finish_reason != "tool_calls":
        print(f"[MODEL]: {message.content}")
        break

    # Remember the model's request and execute every tool call it contains
    messages.append(message)

    for tool_call in message.tool_calls:
        function_name = tool_call.function.name
        arguments = json.loads(tool_call.function.arguments)
        print(f"[TOOL CALL]: {function_name}({arguments.get('path', '')})")

        # Dispatch through the registry, the loop never needs to know a tool by name
        tool_function = TOOL_FUNCTIONS.get(function_name)
        if tool_function is None:
            result = f"[Error]: the {function_name} tool does not exist"
        else:
            result = tool_function(**arguments)
        print(f"[TOOL RESULT]: {result}")

        # Report the outcome back so the model can observe the consequence of its action
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": result,
        })
# ------------------------------------------------------------
```

With the loop in place our AI agent is basically complete. The model proposes, the registry dispatches and the conversation keeps growing until the model decides the work is done.

The task we give it this time is the chain that broke in the previous chapter. Read a file, translate its content and write the result into a new file. Since every step feeds the next, this task needs multiple turns that the single pass assistant could not execute.

Run `python 4_simplest_agent_loop.py` and use the following input.

*"Read whatever SAMPLE_INPUT_1.txt, translate it to spanish, create a new file SAMPLE_INPUT_2_SPANISH.txt."*

Here is an exemplary run:

```text
[USER INPUT]: Read whatever SAMPLE_INPUT_1.txt, translate it to spanish, create a new file SAMPLE_INPUT_2_SPANISH.txt.
[TOOL CALL]: read_file(SAMPLE_INPUT_1.txt)
[TOOL RESULT]: Hello how are you?
[TOOL CALL]: write_file(SAMPLE_INPUT_2_SPANISH.txt)
[TOOL RESULT]: [write_file tool output]: Wrote 18 characters to agent_workspace/SAMPLE_INPUT_2_SPANISH.txt
[MODEL]: Done! Here's what I did:

1. **Read** `SAMPLE_INPUT_1.txt` — it contained: "Hello how are you?"
2. **Translated** it to Spanish: "Hola, ¿cómo estás?"
3. **Created** `SAMPLE_INPUT_2_SPANISH.txt` with the Spanish translation.
```

Wee see that the request that stranded the assistant one chapter ago now runs to completion.

The first turn emits only the read, because the write needs content the model does not have yet. The harness executes the read, appends "Hello how are you?" to the message history and calls the model again. Now the content exists in the conversation, so the second turn emits the write with the translation already inside its `content` argument. That result is reported back as well and the third turn finishes with `"stop"`, which breaks the loop. The assistant even quotes the original English sentence, proof that the tool result genuinely reached the model. The filetree confirms that the Spanish file now exists.

```text
agent_workspace
├── goodbye.py
├── hello.py
├── SAMPLE_INPUT_1.txt
└── SAMPLE_INPUT_2_SPANISH.txt
```

This exact cycle is the heart of every agent harness. Almost every chapter that follows decides what goes into it, which mostly means managing the context more efficiently.

