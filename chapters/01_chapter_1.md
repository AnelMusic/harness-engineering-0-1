## Chapter 1: The simplest assistant possible

Everything starts with a single LLM call and it is worth running once just to feel how little it does. You hand the model a request, it predicts an answer and the program ends. No tools, no loop, no memory. That is all `1_simplest_assistant.py` does but every later script builds on it and the gap it leaves open is exactly what chapter 2 later closes.

The script is organized in three blocks.

- `CONFIG` holds everything you might want to change. It names the model, the API key and the provider URL. Each of them can be set in a `.env` file and otherwise points at the local Qwen4 from the setup.
- `SETUP` creates an OpenAI client and defines a short system prompt that tells the model it is a helpful AI assistant.
- `RUN` is the actual program. It creates an `agent_workspace` folder, reads the user's input query from the terminal, sends it to the model and prints the answer.

```python
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv(override=True)

# CONFIG
# Local Qwen4 through Ollama by default, any OpenAI compatible API through .env
MODEL = os.getenv("MODEL", "qwen4-agent")
MODEL_API_KEY = os.getenv("MODEL_API_KEY", "ollama")
CLIENT_BASE_URL = os.getenv("CLIENT_BASE_URL", "http://localhost:11434/v1")
WORKDIR = os.getcwd()
MAX_TOKENS = 8000
# ------------------------------------------------------------

# SETUP
client = OpenAI(base_url=CLIENT_BASE_URL, api_key=MODEL_API_KEY)

SYSTEM_PROMPT = """You are a helpful AI assistant."""

def create_workspace(workdir=WORKDIR):
    results_dir = os.path.join(workdir, "agent_workspace")
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        print(f"Created workspace directory at {results_dir}")
# ------------------------------------------------------------

# RUN
# Prepare the workspace and read the user's request
create_workspace()
input_query = input("[USER INPUT]: ")

# Build the system and user message respecting the openai format
system_message = {"role": "system", "content": SYSTEM_PROMPT}
user_message = {"role": "user", "content": input_query}

# Call the model: a single pass, no tools, no loop
response = client.chat.completions.create(
    model=MODEL,
    messages=[system_message, user_message],
    tools=None,
    max_completion_tokens=MAX_TOKENS,
    extra_body={"thinking": {"type": "disabled"}},
)

# Extract the model's message
message = response.choices[0].message
print(f"[MODEL]: {message.content}")
# ------------------------------------------------------------
```

We call the model in the OpenAI compatible format, where a conversation is a list of messages and each message carries a role. Here we only need a system message and a user message. The system message carries the system prompt from `SETUP` and user message is whatever the user typed into the terminal. This format is the de facto standard, almost every provider and local inference server speaks it, so the code stays portable whatever model you prefer.

We use Qwen4-35B-A3B running locally through Ollama, so every chapter runs without an API key and without paying per call. [SETUP.md](../SETUP.md) shows how to install it. The model hardly matters though. To swap in Kimi, Claude, GPT, Gemini or DeepSeek, set `MODEL`, `CLIENT_BASE_URL` and `MODEL_API_KEY` in a `.env` file and leave the code as it is. Ollama ignores the key, the placeholder `ollama` only exists because the OpenAI client refuses an empty one. Claude natively speaks its own format called Messages API but offers an OpenAI compatible layer meant for testing, which is enough to follow along here.

Notice that the call sets `tools=None` deliberately. The model can only answer with text and cannot read or change anything on your machine. Run `python 1_simplest_assistant.py` and a session might look like this.

````text
[USER INPUT]: Create a hello world python script for me
[MODEL]: Here's a simple hello world script:

```python
#!/usr/bin/env python3
"""A classic hello world program."""

def main():
    print("Hello, World!")


if __name__ == "__main__":
    main()
```

**To run it:**

1. Save the file as `hello.py`
2. Run it from your terminal:
   ```bash
   python3 hello.py
   ```

**Output:**
```
Hello, World!
```

**A few notes:**

- The `#!/usr/bin/env python3` line (called a shebang) lets you run it directly as `./hello.py` after making it executable with `chmod +x hello.py`. It's optional on Windows.
- The `if __name__ == "__main__":` guard means `main()` only runs when the file is executed directly, not when it's imported as a module by another script.
- For the absolute simplest version, a single line does the job:
  ```python
  print("Hello, World!")
  ```

Let me know if you'd like me to add anything — command-line arguments, a specific Python version, or something more elaborate.
````

LLMs are trained to be helpful, so since it cannot create the file yet, it did the next best thing and printed the entire script in its answer. You could copy it into a file by hand but a tool that does it for you is certainly more convenient. Closing that gap is what we tackle next.

