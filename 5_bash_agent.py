from openai import OpenAI
from dotenv import load_dotenv
import json
import os
import subprocess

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

SYSTEM_PROMPT = f"""You are an AI coding assistant working inside {WORKDIR}/agent_workspace. Your tools already start there, so use relative paths.

When a request needs something done on this machine, do it with your tools and then report what you did."""

WORKSPACE_DIR = os.path.abspath(os.path.join(WORKDIR, "agent_workspace"))


def create_workspace():
    if not os.path.exists(WORKSPACE_DIR):
        os.makedirs(WORKSPACE_DIR)
        print(f"Created workspace directory at {WORKSPACE_DIR}")
# ------------------------------------------------------------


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

READ_FILE_DEFINITION = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read the text content of a file at the given path inside the agent_workspace workspace",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path of the file to read"},
            },
            "required": ["path"],
        },
    },
}

BASH_DEFINITION = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a bash command inside the agent_workspace workspace and return its output",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command to execute"},
            },
            "required": ["command"],
        },
    },
}

TOOLS = [WRITE_FILE_DEFINITION, READ_FILE_DEFINITION, BASH_DEFINITION]
# ------------------------------------------------------------


# TOOL IMPLEMENTATION
# The real Python functions behind the definitions, executed only on our machine
def workspace_path(path):
    full_path = os.path.abspath(os.path.join(WORKSPACE_DIR, path))
    if not full_path.startswith(WORKSPACE_DIR + os.sep):
        return None
    return full_path


def write_file(path, content):
    full_path = workspace_path(path)
    if full_path is None:
        return f"[Error]: the path {path} must stay inside the workspace"
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    with open(full_path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"[write_file tool output]: Wrote {len(content)} characters to agent_workspace/{path}"


def read_file(path):
    full_path = workspace_path(path)
    if full_path is None:
        return f"[Error]: the path {path} must stay inside the workspace"
    if not os.path.isfile(full_path):
        return f"[Error]: the file {path} does not exist"
    with open(full_path, "r", encoding="utf-8") as f:
        return f.read()


# The guard, destructive patterns are blacklisted before anything executes
BASH_TIMEOUT = 180
MAX_OUTPUT_CHARS = 8000
HEAD_CHARS = 2000
TAIL_CHARS = MAX_OUTPUT_CHARS - HEAD_CHARS
DANGEROUS_PATTERNS = [
    "rm -rf", "rm -fr", "rmdir /s", "del /f", "del /s", "format c",
    "mkfs", "dd if=", "shutdown", ":(){", "| sh", "| bash",
]


def bash(command):
    lowered = command.lower()
    for pattern in DANGEROUS_PATTERNS:
        if pattern in lowered:
            return f"[Error]: the command was blocked by the safety guard, it contains the blacklisted pattern {pattern}"

    try:
        completed = subprocess.run(
            ["bash", "-c", command],
            cwd=WORKSPACE_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=BASH_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        return f"[Error]: the command did not finish within {BASH_TIMEOUT} seconds"

    output = completed.stdout + completed.stderr
    if len(output) > MAX_OUTPUT_CHARS:
        # The tail gets the larger share, errors and results live at the end
        output = (
            output[:HEAD_CHARS]
            + f"\n... [{len(output) - MAX_OUTPUT_CHARS} characters omitted from the middle, first {HEAD_CHARS} and last {TAIL_CHARS} shown] ...\n"
            + output[-TAIL_CHARS:]
        )
    return f"exit code {completed.returncode}\n{output}"


# The registry maps tool names to functions, the loop looks names up here instead of hardcoding them
TOOL_FUNCTIONS = {
    "write_file": write_file,
    "read_file": read_file,
    "bash": bash,
}
# ------------------------------------------------------------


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
        print(f"[TOOL CALL]: {function_name}({arguments.get('path') or arguments.get('command', '')})")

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
