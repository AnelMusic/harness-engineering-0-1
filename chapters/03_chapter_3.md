## Chapter 3: Tool dispatch pattern

In chapter 2 we mentioned the drawback of checking the tool name with a plain if-statement. In this chapter we replace that lazy check with a dispatch pattern and show why it pays off by adding a second tool, `read_file`.

Like every tool, `read_file` needs the same three steps.

1. A definition so the model knows the tool exists.
2. An implementation that does the work.
3. A connection between the tool name the model sends and the function that has to run.

That third step is where the lazy name check starts to hurt. If we kept it, the inside of the for loop would grow one `if` per tool, roughly like this:

```python
        if function_name == "write_file":
            result = write_file(**arguments)
        if function_name == "read_file":
            result = read_file(**arguments)
        if function_name == "some_future_tool":
            result = some_future_tool(**arguments)
        # ... one more branch for every tool we ever add
        else:
            result = f"[Error]: the {function_name} tool does not exist"
```

Managing three tools this way may be fine but as tools add up this becomes rather cumbersome.

In real agent frameworks you simply hand over a new tool and the code that runs the loop never has to learn its name, whether you have three tools or three hundred. The question is how we can get the same property in our harness. 

The solution is surprisingly simple and a well-known pattern in software development. All we need is a registry that maps tool names to functions. This way `RUN` no longer needs to know any tool name in advance. It simply looks up the name the model produced and calls it's respective function. Keeping definition, implementation and registration separate lets us add tools without ever touching the run side. Still, definition, implementation and registration must agree on names, otherwise argument unpacking or the lookup fails. 

> Modern frameworks solve this via e.g. decorators. We deliberately do not patch it here because there is a real learning benefit in seeing the actual wiring. The model only sees a JSON schema, it answers with text naming a function and its arguments. The registry is a simple dictionary.

Adding a tool now means the following.

1. Create a tool definition.
2. Implement its function.
3. Add it to the registry.

`3_simplest_assistant_read_file_tool_and_dispatch_pattern.py` changes the previous script in three ways. It adds `read_file`, moves workspace path resolution into a shared helper and replaces the hardcoded `if function_name == ...` check with a registry lookup. It is still a single model pass with no loop and no result reported back.

So far every response carried a single tool call. The model can also bundle several of them into one response. Now, we can run `python 3_simplest_assistant_read_file_tool_and_dispatch_pattern.py` with a query that invites the model to emit multiple calls at once, using the following query:

*"Create two files for me. A hello.py that defines a main function printing Hello and calls it under the usual guard and a goodbye.py that does the same but prints Goodbye."*


```text
[USER INPUT]: Create two files for me. A hello.py that defines a main function printing Hello and calls it under the usual guard and a goodbye.py that does the same but prints Goodbye.
[TOOL CALL]: write_file(hello.py)
[TOOL RESULT]: [write_file tool output]: Wrote 70 characters to agent_workspace/hello.py
[TOOL CALL]: write_file(goodbye.py)
[TOOL RESULT]: [write_file tool output]: Wrote 72 characters to agent_workspace/goodbye.py
```

We see, that both files exist hence the task is complete. This is the kind of multi step request a single pass assistant can pull off. 

The model worked out both calls and bundled them into one response. That response reaches us as a list under `message.tool_calls`, which is exactly what gives the for loop from the previous chapter something to iterate over. The model emits both calls at once and our Python loop executes them one by one in order.

Keep in mind that this works only because the two actions are independent and the request already contains everything needed to perform them. The path and full content of each file are spelled out up front, so neither write waits on the outcome of the other. As soon as a call depends on the output of a predecessor, this breaks.

> Independence is a prerequisite but not a guarantee for parallel calling. The model may still resolve each tool call individually. In a single pass assistant like this one every file after the first would simply never get created.

The assistant can now create and read files but it still operates blind. We print the tool result to the terminal and the model itself never sees it. To expose the gap we need a task whose steps must happen in order, each depending on what came before.

Place a file named `SAMPLE_INPUT_1.txt` containing a line of English text into `agent_workspace`, run `python 3_simplest_assistant_read_file_tool_and_dispatch_pattern.py` and ask it to read that file, translate the contents and save the translation to a new file named `SAMPLE_OUTPUT_SPANISH_1.txt`.

A session looks like this.

```text
[USER INPUT]: Read the content in SAMPLE_INPUT_1.txt, translate it to spanish and write it into a file named SAMPLE_OUTPUT_SPANISH_1.txt
[TOOL CALL]: read_file(SAMPLE_INPUT_1.txt)
[TOOL RESULT]: Hello how are you?
```

Again, we see that the model clearly understood the task. The translation needs the content, the content sits in a file, so the only sensible first move is the read and which is precisely the one tool call it emitted.

The issue comes afterwards. "Hello how are you?" is printed to the terminal and then the program ends, because a single pass has no second call. The result is never appended to a message history, so the model never sees what it read and cannot know what to translate. `SAMPLE_OUTPUT_SPANISH_1.txt` is never created.

What the assistant is lacking is the ability to execute a chain of dependent actions.

