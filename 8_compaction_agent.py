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
# How many model calls without a todo update before the harness shows the list again
TODO_STALENESS_ROUNDS = 5
# Compact at roughly 15 percent of the 256K window, retune it for your model
COMPACTION_TRIGGER_TOKENS = 40_000
# The newest messages survive compaction word for word
RECENT_MESSAGES_KEPT = 10
# Upper bound for the summary so it cannot grow with every compaction
SUMMARY_MAX_TOKENS = 8_000
# ------------------------------------------------------------


# SETUP
client = OpenAI(base_url=CLIENT_BASE_URL, api_key=MODEL_API_KEY)

PLAN_SYSTEM_PROMPT = f"""You are a planning agent working inside {WORKDIR}/agent_workspace. Your tools already start there, so use relative paths. You are in planning mode. Research the user's task with your read-only tools read_file and bash, then develop a concrete step by step plan. Ask clarifying questions at most once and only if the task is truly ambiguous, bundle every open point into that single round and decide sensible defaults for the rest, stating the defaults you chose in the plan. Do not attempt to create, modify or delete anything. Never call start_implementation on your own initiative. Present the plan, then wait for the user's reply. Only once the user clearly instructs you to start implementing, call start_implementation with the complete final plan, recognizing their intent from whatever wording they use. Never tell the user which words to type and never ask them to use specific phrases. Until then keep refining the plan whenever the user gives feedback."""

RUN_SYSTEM_PROMPT = f"""You are an AI coding assistant working inside {WORKDIR}/agent_workspace. Your tools already start there, so use relative paths.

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

BASH_READONLY_DEFINITION = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a read-only bash command for research inside the agent_workspace workspace, anything that creates, modifies or deletes files is blocked",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The read-only bash command to execute"},
            },
            "required": ["command"],
        },
    },
}

# The todo tool takes the complete list on every call, an update replaces the
# previous state wholesale. That full replacement semantics keeps the tool
# stateless from the model's perspective, it never has to remember an item id
# or merge a patch into something it cannot see
TODO_DEFINITION = {
    "type": "function",
    "function": {
        "name": "todo",
        "description": "Replace the task list with the given items. Use it to break work with several steps into tasks, mark items completed as they are genuinely finished and refine the list when a task turns out to hide subtasks. Do not call it turn by turn to log progress, the list is a plan, not a heartbeat.",
        "parameters": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "description": "The complete task list, every call replaces the previous list",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string", "description": "Short imperative description of the task"},
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed"],
                                "description": "pending means not started, in_progress means currently working on it, completed means done",
                            },
                        },
                        "required": ["text", "status"],
                    },
                },
            },
            "required": ["items"],
        },
    },
}

START_IMPLEMENTATION_DEFINITION = {
    "type": "function",
    "function": {
        "name": "start_implementation",
        "description": "Call this only after the user has clearly instructed you to start implementing, never on your own initiative. Pass the complete final plan that will be executed.",
        "parameters": {
            "type": "object",
            "properties": {
                "plan": {"type": "string", "description": "The complete final plan that will be executed"},
            },
            "required": ["plan"],
        },
    },
}

# The todo tool belongs to execution only, planning already produces
# the plan, the todo list is how execution remembers it
PLAN_TOOLS = [READ_FILE_DEFINITION, BASH_READONLY_DEFINITION, START_IMPLEMENTATION_DEFINITION]
RUN_TOOLS = [WRITE_FILE_DEFINITION, READ_FILE_DEFINITION, BASH_DEFINITION, TODO_DEFINITION]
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

# The planning mode guard, a second tripwire for everything that mutates the system.
# Like the first one it is a substring check, so it trades precision for simplicity
MUTATING_PATTERNS = [
    ">", "mkdir", "touch", "rm ", "mv ", "cp ", "rmdir",
    "sed -i", "chmod", "chown", "ln -s", "truncate",
    "pip install", "pip uninstall", "npm install", "git commit", "git push",
]


def run_bash(command, readonly):
    lowered = command.lower()
    for pattern in DANGEROUS_PATTERNS:
        if pattern in lowered:
            return f"[Error]: the command was blocked by the safety guard, it contains the blacklisted pattern {pattern}"

    if readonly:
        for pattern in MUTATING_PATTERNS:
            if pattern in lowered:
                return f"[Error]: planning mode is read-only, the command was blocked because it contains {pattern}. Call start_implementation once the user instructs you to build"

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


def bash(command):
    return run_bash(command, readonly=False)


def bash_readonly(command):
    return run_bash(command, readonly=True)


# The task list is harness side state. The model never holds it, it sends full
# replacements and observes the rendered result that comes back as a tool message
TODO_ITEMS = []
TODO_STATUS_MARKERS = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}


def render_todos():
    """The one canonical view of the task list, a single glance shows what is left to do."""
    if not TODO_ITEMS:
        return "(the task list is empty)"
    finished = [item for item in TODO_ITEMS if item["status"] == "completed"]
    rows = [
        f"{TODO_STATUS_MARKERS[item['status']]} {number}. {item['text']}"
        for number, item in enumerate(TODO_ITEMS, start=1)
    ]
    rows.append(f"{len(finished)}/{len(TODO_ITEMS)} tasks completed")
    return "\n".join(rows)


def todo(items):
    """Replace the whole task list once every task passes the checks. A bad call
    returns one error string that names every problem, so the model can fix all
    of them in its next call and the loop never crashes."""
    if not isinstance(items, list) or not items:
        return "[Error]: send the complete task list, at least one task with a text and a status"

    problems = []
    for number, task in enumerate(items, start=1):
        if not isinstance(task, dict):
            problems.append(f"task {number} is not an object")
            continue
        if not isinstance(task.get("text"), str) or not task["text"].strip():
            problems.append(f"task {number} has no text")
        if task.get("status") not in TODO_STATUS_MARKERS:
            problems.append(f"task {number} needs the status pending, in_progress or completed")

    working_on = [
        number for number, task in enumerate(items, start=1)
        if isinstance(task, dict) and task.get("status") == "in_progress"
    ]
    if len(working_on) > 1:
        problems.append(f"tasks {', '.join(map(str, working_on))} are all in_progress, keep the one you are working on right now")

    if problems:
        return "[Error]: " + "; ".join(problems)

    TODO_ITEMS[:] = [{"text": task["text"].strip(), "status": task["status"]} for task in items]
    return f"The task list is now\n{render_todos()}"


def has_unfinished_todos():
    """Only remind while some task is still open."""
    return not all(item["status"] == "completed" for item in TODO_ITEMS)


def todo_reminder():
    """The current task list plus a gentle hint to update it."""
    return (
        "<harness_note>\nYour current task list:\n"
        f"{render_todos()}\n"
        "If tasks are finished, update their status. If a task is stuck or goes beyond what\n"
        "the user asked for, stop and tell the user instead of trying again and again.\n"
        "Otherwise continue your work.\n"
        "</harness_note>"
    )


# Two registries, one per mode, dispatch only ever finds tools the mode allows
PLAN_TOOL_FUNCTIONS = {
    "read_file": read_file,
    "bash": bash_readonly,
}

RUN_TOOL_FUNCTIONS = {
    "write_file": write_file,
    "read_file": read_file,
    "bash": bash,
    "todo": todo,
}
# ------------------------------------------------------------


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
# ------------------------------------------------------------


# RUN
def run_agent_loop(messages, tools, tool_functions):
    """One conversation round, keeps executing tool calls until the model answers in plain text.
    Returns the plan when the model signals the switch through start_implementation, otherwise None."""
    quiet_calls = 0
    while True:
        # Measure the conversation first and compact it if it has grown too large
        maybe_compact(messages)

        # After TODO_STALENESS_ROUNDS calls without a todo update the harness
        # appends the current list as a reminder and restarts the counter
        if "todo" in tool_functions and has_unfinished_todos() and quiet_calls >= TODO_STALENESS_ROUNDS:
            messages.append({"role": "user", "content": todo_reminder()})
            print("[HARNESS]: todo reminder appended")
            quiet_calls = 0

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            max_completion_tokens=MAX_TOKENS,
            extra_body={"thinking": {"type": "disabled"}},
        )

        message = response.choices[0].message
        finish_reason = response.choices[0].finish_reason

        # Breaking condition: anything that is not tool_calls means the model is done acting
        if finish_reason != "tool_calls":
            print(f"[MODEL]: {message.content}")
            return None

        # Store the assistant message as a plain dict like every other message
        messages.append(message.model_dump(exclude_unset=True))

        for tool_call in message.tool_calls:
            function_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            if "items" in arguments:
                detail = f"{len(arguments['items'])} tasks"
            else:
                detail = arguments.get("path") or arguments.get("command") or arguments.get("plan", "")[:80]
            print(f"[TOOL CALL]: {function_name}({detail})")

            # MODE SWITCH
            # The way out of planning mode is a tool call, the model infers the user's intent
            # and the harness hands the plan to the main loop. No tool result is recorded,
            # execution starts with a fresh conversation anyway
            if function_name == "start_implementation":
                plan = arguments.get("plan", "").strip()
                print("[HARNESS]: the agent starts implementing the plan")
                print(f"\n{plan}\n")
                return plan or "Implement the plan we agreed on in planning mode."

            # Dispatch through the mode's registry, tools outside it are rejected
            tool_function = tool_functions.get(function_name)
            if tool_function is None:
                result = f"[Error]: the {function_name} tool is not available in this mode"
            else:
                result = tool_function(**arguments)

            # The task list is the one tool result worth printing
            if function_name == "todo":
                print(f"[TOOL RESULT]: {result}")

            # Report the outcome back so the model can observe the consequence of its action
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

        # Count the model calls since the last todo update, a todo call starts over
        quiet_calls += 1
        if any(tool_call.function.name == "todo" for tool_call in message.tool_calls):
            quiet_calls = 0


# Prepare the workspace, the session starts in execution mode
create_workspace()
print("[HARNESS]: ===== EXECUTION MODE, full toolset =====")
print("[HARNESS]: type PLAN_ON to enter planning mode and PLAN_OFF to leave it.")

# The conversation is a growing list, it is the agent's only memory,
# it survives the manual mode toggles, only the switch to execution starts fresh
messages = [{"role": "system", "content": RUN_SYSTEM_PROMPT}]
mode = "run"


def set_mode(new_mode):
    """Swap the system prompt and announce the mode, the toolset follows the mode."""
    global mode
    mode = new_mode
    messages[0] = {"role": "system", "content": PLAN_SYSTEM_PROMPT if mode == "plan" else RUN_SYSTEM_PROMPT}
    if mode == "plan":
        print("[HARNESS]: ===== PLANNING MODE, read-only research tools =====")
    else:
        print("[HARNESS]: ===== EXECUTION MODE, full toolset =====")


# One ongoing session, the user toggles the mode with commands and the model
# can leave planning mode itself through the start_implementation tool
while True:
    user_input = input("[USER]: ")
    command = user_input.strip().upper()

    if command == "PLAN_ON":
        if mode != "plan":
            set_mode("plan")
        continue
    if command == "PLAN_OFF":
        if mode != "run":
            set_mode("run")
        continue
    if command == "":
        continue

    messages.append({"role": "user", "content": user_input})
    tools = PLAN_TOOLS if mode == "plan" else RUN_TOOLS
    tool_functions = PLAN_TOOL_FUNCTIONS if mode == "plan" else RUN_TOOL_FUNCTIONS
    plan = run_agent_loop(messages, tools, tool_functions)

    if plan:
        # The old task list belonged to the previous task, execution begins blank
        TODO_ITEMS.clear()
        with open(os.path.join(WORKSPACE_DIR, "PLAN.md"), "w", encoding="utf-8") as f:
            f.write(plan)
        plan_note = "\n\nThe approved plan is persisted as PLAN.md inside the agent_workspace workspace. Use the read_file tool to read it back whenever you lose sight of the agreed steps."
        messages = [
            {"role": "system", "content": RUN_SYSTEM_PROMPT},
            {"role": "user", "content": plan + plan_note},
        ]
        set_mode("run")
        run_agent_loop(messages, RUN_TOOLS, RUN_TOOL_FUNCTIONS)
# ------------------------------------------------------------
