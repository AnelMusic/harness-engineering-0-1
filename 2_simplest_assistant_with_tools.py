from openai import OpenAI
from dotenv import load_dotenv
import json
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

SYSTEM_PROMPT = f"""You are an AI coding assistant working inside {WORKDIR}/agent_workspace. Your tools already start there, so use relative paths.

When a request needs something done on this machine, do it with your tools and then report what you did."""


def create_workspace(workdir=WORKDIR):
    results_dir = os.path.join(workdir, "agent_workspace")
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        print(f"Created workspace directory at {results_dir}")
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

TOOLS = [WRITE_FILE_DEFINITION]
# ------------------------------------------------------------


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
# ------------------------------------------------------------


# RUN
# Prepare the workspace and read the user's request
create_workspace()
input_query = input("[USER INPUT]: ")

# Build the system and user message respecting the openai format
system_message = {"role": "system", "content": SYSTEM_PROMPT}
user_message = {"role": "user", "content": input_query}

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
# ------------------------------------------------------------
