from openai import OpenAI
from dotenv import load_dotenv
import itertools
import difflib
import json
import os
import queue
import subprocess
import threading
import time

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
# Compacted tool results are saved here, a new session overwrites the folder
CONTEXT_DIR_NAME = ".context"
MIN_RESULT_CHARS = 400
RECENT_RESULTS_KEPT = 3
# The summarizer runs if compaction stays above this share of the trigger
COMPACTION_TARGET_FRACTION = 0.75
# A longer result enters as a preview, the full text goes to .context
RESULT_INLINE_MAX_CHARS = 8_000
# All results of one round share this budget, each keeps at least a short preview
ROUND_INLINE_MAX_CHARS = 24_000
PREVIEW_MIN_CHARS = 1_000
# One folder per skill, kept outside the workspace
SKILLS_DIR = os.path.join(WORKDIR, "skills")
# How often the Stop hook may send the model back to work in one conversation.
# Without a cap a model that cannot finish its list would be sent back forever,
# two nudges is a baseline chosen to illustrate the mechanism, not a finding
STOP_NUDGES_MAX = 2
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

# Changing a file with write_file means sending all of it again. An edit sends
# only the spot that changes and what goes there instead
EDIT_FILE_DEFINITION = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": "Change an existing file inside the agent_workspace workspace by replacing one exact piece of text. old_text must match the file exactly and appear only once, so include a few surrounding lines when the text alone is not unique. Use this for every change to an existing file and write_file only for new files or complete rewrites.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path of the file to edit"},
                "old_text": {"type": "string", "description": "The exact text to replace, copied from the file"},
                "new_text": {"type": "string", "description": "The text that takes its place"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
}

READ_FILE_DEFINITION = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read the text content of a file at the given path inside the agent_workspace workspace. For a large file pass offset and limit to read only some of its lines",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path of the file to read"},
                "offset": {"type": "integer", "description": "First line to read, counting from 1"},
                "limit": {"type": "integer", "description": "How many lines to read"},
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

# The twin of bash for slow work. The model picks one of the two for every
# command, so the description has to make the difference clear
BASH_ASYNC_DEFINITION = {
    "type": "function",
    "function": {
        "name": "bash_async",
        "description": "Start a slow bash command such as an install, a build or a full test run in the background and return a job id at once. The output arrives in the conversation when the job finishes, so keep working on anything that does not depend on it. Call wait_for_job once your next step needs the output. Use bash for quick commands.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command to run in the background"},
            },
            "required": ["command"],
        },
    },
}

# Without this tool the only way to wait for a job would be to end the turn
# with an answer the model cannot give yet
WAIT_FOR_JOB_DEFINITION = {
    "type": "function",
    "function": {
        "name": "wait_for_job",
        "description": "Wait until a background job has finished and return its output. Call it when your next step needs the result and nothing else is left to do in the meantime.",
        "parameters": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "The job id that bash_async returned, for example job_1"},
            },
            "required": ["job_id"],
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

LOAD_SKILL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "load_skill",
        "description": "Read the instructions of a skill from the list in the system prompt. Call it before you plan or start work the skill covers.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "The name of the skill as listed in the system prompt"},
            },
            "required": ["name"],
        },
    },
}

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

# Todo and delegation belong to execution only, a sub agent may write
# which planning must not. The sub agent gets the execution toolset minus
# delegate and todo, so it cannot spawn sub agents or overwrite the task list
PLAN_TOOLS = [READ_FILE_DEFINITION, BASH_READONLY_DEFINITION, LOAD_SKILL_DEFINITION, START_IMPLEMENTATION_DEFINITION]
SUBAGENT_TOOLS = [WRITE_FILE_DEFINITION, EDIT_FILE_DEFINITION, READ_FILE_DEFINITION, BASH_DEFINITION, LOAD_SKILL_DEFINITION]
RUN_TOOLS = SUBAGENT_TOOLS + [TODO_DEFINITION, DELEGATE_DEFINITION, BASH_ASYNC_DEFINITION, WAIT_FOR_JOB_DEFINITION]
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


def edit_file(path, old_text, new_text):
    full_path = workspace_path(path)
    if full_path is None:
        return f"[Error]: the path {path} must stay inside the workspace"
    if not os.path.isfile(full_path):
        return f"[Error]: the file {path} does not exist, create it with write_file"
    with open(full_path, "r", encoding="utf-8") as f:
        content = f.read()

    # The text has to point at exactly one spot, otherwise the edit could land anywhere
    count = content.count(old_text) if old_text else 0
    if count == 0:
        return f"[Error]: old_text was not found in {path}. Copy it exactly from the file, including spaces and line breaks"
    if count > 1:
        return f"[Error]: old_text appears {count} times in {path}. Add a few surrounding lines until it appears only once"

    new_content = content.replace(old_text, new_text, 1)
    with open(full_path, "w", encoding="utf-8") as f:
        f.write(new_content)

    # The diff shows the model what really changed, one line of context is enough
    diff = difflib.unified_diff(content.splitlines(), new_content.splitlines(), f"a/{path}", f"b/{path}", n=1, lineterm="")
    return f"[edit_file tool output]: Edited agent_workspace/{path}\n" + "\n".join(diff)


def read_file(path, offset=None, limit=None):
    full_path = workspace_path(path)
    if full_path is None:
        return f"[Error]: the path {path} must stay inside the workspace"
    if not os.path.isfile(full_path):
        return f"[Error]: the file {path} does not exist"
    with open(full_path, "r", encoding="utf-8") as f:
        content = f.read()
    if offset is None and limit is None:
        return content

    # A range returns only those lines and says where they sit in the file
    lines = content.splitlines(keepends=True)
    start = max(1, offset or 1)
    end = min(len(lines), start - 1 + (limit or len(lines)))
    return f"[lines {start} to {end} of {len(lines)}]\n" + "".join(lines[start - 1:end])


# The guard, destructive patterns are blacklisted before anything executes.
# The output is no longer capped here, the arrival budget in the loop keeps it small reversibly
BASH_TIMEOUT = 180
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
    return f"exit code {completed.returncode}\n{output}"


def bash(command):
    return run_bash(command, readonly=False)


def bash_readonly(command):
    return run_bash(command, readonly=True)


# A slow command blocks the whole loop, so it runs in a thread of its own. The
# thread only fills in its job and signals that it is done, everything the
# model sees is written to the conversation by the loop thread, which keeps
# the messages list free of locks
JOBS = {}
finished_jobs = queue.Queue()
job_counter = itertools.count(1)


def run_job(job_id):
    job = JOBS[job_id]
    try:
        job["output"] = run_bash(job["command"], readonly=False)
    except Exception as error:
        # A thread that dies silently would leave the loop waiting forever
        job["output"] = f"[Error]: the job could not run, {error}"
    job["seconds"] = round(time.monotonic() - job["started"])
    job["done"].set()
    finished_jobs.put(job_id)


def bash_async(command):
    """Start the command in a daemon thread and return at once. The result
    is not a tool result, it joins the conversation when the job finishes."""
    job_id = f"job_{next(job_counter)}"
    JOBS[job_id] = {
        "command": command,
        "output": "",
        "delivered": False,
        "started": time.monotonic(),
        "done": threading.Event(),
    }
    threading.Thread(target=run_job, args=(job_id,), daemon=True).start()
    return f"Started {job_id} in the background. Keep working on anything that does not depend on it. Its output arrives in the conversation when it finishes, or call wait_for_job once your next step needs it."


def job_report(job_id):
    """What the model reads about a finished job. The runtime tells it whether
    the command was worth sending to the background."""
    job = JOBS[job_id]
    return f"{job_id} finished after {job['seconds']} s, command {job['command']}\n{job['output']}"


def wait_for_job(job_id):
    """Block until the job has finished and return its output as the tool result."""
    job = JOBS.get(job_id)
    if job is None:
        return f"[Error]: there is no job called {job_id}"
    if job["delivered"]:
        return f"[Error]: {job_id} already finished, its output is earlier in the conversation"
    job["done"].wait()
    job["delivered"] = True
    return job_report(job_id)


def pending_jobs():
    """Jobs whose output has not reached the conversation yet, running or not."""
    return [job_id for job_id, job in JOBS.items() if not job["delivered"]]


def deliver_finished_jobs(messages, block=False):
    """Move finished jobs into the conversation as ordinary user messages. With
    block the call waits for the next job, which is how the harness waits for
    work the model can no longer do without."""
    job_ids = []
    while True:
        try:
            # Block only until the first job that still has to be delivered
            job_id = finished_jobs.get(block=block and not job_ids)
        except queue.Empty:
            break
        # wait_for_job may have handed this job over already
        if not JOBS[job_id]["delivered"]:
            job_ids.append(job_id)
    for job_id in job_ids:
        JOBS[job_id]["delivered"] = True
        print(f"[HARNESS]: {job_id} finished, its output joins the conversation")
        # A job output is a user message the ladder never stubs, so the
        # arrival budget is the only thing that keeps it small
        output = admit_result(job_report(job_id), "job-output")
        messages.append({
            "role": "user",
            "content": f"<job_finished>\n{output}\n</job_finished>",
        })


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


def parse_skill(text):
    """Split a SKILL.md into frontmatter fields and body, no YAML library needed.
    Returns None when the file has no frontmatter."""
    parts = text.split("---", 2)
    if len(parts) != 3 or parts[0].strip():
        return None
    fields = {}
    for line in parts[1].strip().splitlines():
        key, separator, value = line.partition(":")
        if separator:
            fields[key.strip()] = value.strip()
    return fields, parts[2].strip()


def discover_skills():
    """One folder per skill. A skill without a description is skipped, because the
    description is the only thing that lets the model decide to load it."""
    skills = {}
    if not os.path.isdir(SKILLS_DIR):
        return skills
    for folder in sorted(os.listdir(SKILLS_DIR)):
        path = os.path.join(SKILLS_DIR, folder, "SKILL.md")
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            parsed = parse_skill(f.read())
        if parsed is None or not parsed[0].get("description"):
            print(f"[HARNESS]: skipped the skill in {folder}, its SKILL.md needs frontmatter with a description")
            continue
        fields, body = parsed
        skills[fields.get("name", folder)] = {"description": fields["description"], "body": body}
    return skills


SKILLS = discover_skills()

# Level one of progressive disclosure, one line per skill in both prompts
if SKILLS:
    skill_list = "\n".join(f"- {name}: {skill['description']}" for name, skill in SKILLS.items())
    skills_text = f"\n\nYou have skills, packaged instructions for specific kinds of work. Before you plan or start work that matches a skill, call load_skill with its name and follow what it says. The available skills are\n{skill_list}"
    PLAN_SYSTEM_PROMPT += skills_text
    RUN_SYSTEM_PROMPT += skills_text


def load_skill(name):
    """Level two, the full instructions enter the conversation as an ordinary
    tool result, so compaction treats them like any other."""
    if name not in SKILLS:
        return f"[Error]: {name} is not in the skill list, pick one of {', '.join(sorted(SKILLS))}"
    return f"[Skill {name} loaded, follow these instructions for the work it covers]\n\n{SKILLS[name]['body']}"


# The run prompt plus one paragraph, so the sub agent inherits the skill list
# and every habit of the main agent
SUBAGENT_SYSTEM_PROMPT = RUN_SYSTEM_PROMPT + """

You are a sub agent. Another agent gave you one task and cannot be asked questions, so decide sensible defaults yourself. Your conversation starts with that task and nothing else. Work with your tools until you can answer, then reply with the answer alone. Your final message is the only thing the other agent will ever see of your work, so put everything it asked for into it, paths and line numbers included and leave out how you found it."""


# Three registries, one per kind of conversation, dispatch only ever finds tools the conversation allows
PLAN_TOOL_FUNCTIONS = {
    "read_file": read_file,
    "bash": bash_readonly,
    "load_skill": load_skill,
}

SUBAGENT_TOOL_FUNCTIONS = {
    "write_file": write_file,
    "edit_file": edit_file,
    "read_file": read_file,
    "bash": bash,
    "load_skill": load_skill,
}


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


# The main agent is the sub agent plus the tools that belong to the main conversation
RUN_TOOL_FUNCTIONS = {
    **SUBAGENT_TOOL_FUNCTIONS,
    "todo": todo,
    "delegate": delegate,
    "bash_async": bash_async,
    "wait_for_job": wait_for_job,
}
# ------------------------------------------------------------


# COMPACTION
# The conversation is the agent's only memory but a wasting asset, a fuller
# window means slower answers, worse recall and higher cost on every call.
# Compaction trades granular detail for a context small enough to work in.
# Two tiers ascend from lossless to lossy, tool results move to disk and leave
# a stub behind and only when that stops freeing space does the summarizer run.
# The arrival budget keeps every result small before it enters and the
# provider's real token count keeps the gate from trusting a rough estimate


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


def conversation_tokens(messages, counted=(0, 0)):
    """The size of the next request. counted holds the tokens the provider reported
    for an earlier request and how many messages it covered, only the rest is estimated."""
    tokens, covered = counted
    return tokens + sum(estimate_tokens(message_content(message)) for message in messages[covered:])


CONTEXT_DIR = os.path.join(WORKSPACE_DIR, CONTEXT_DIR_NAME)
STUB_PREFIX = "[compacted tool result"

# Names only need to be unique inside the session, a new session overwrites the directory
context_file_counter = itertools.count(1)

# A payload that comes back through read_file points at its original file, not a copy
CONTEXT_FILE_BY_CONTENT = {}

# The full size behind every saved file, so a stub that replaces a preview
# still names the size of the original and not of the preview
CONTEXT_FILE_TOKENS = {}

# Every raw transcript written so far, oldest first, the summary footer lists them
TRANSCRIPT_PATHS = []


def save_context_file(text, name):
    """Persist one payload into .context and return its workspace relative path."""
    os.makedirs(CONTEXT_DIR, exist_ok=True)
    filename = f"{next(context_file_counter):03d}-{name}.txt"
    with open(os.path.join(CONTEXT_DIR, filename), "w", encoding="utf-8") as f:
        f.write(text)
    path = os.path.join(CONTEXT_DIR_NAME, filename)
    CONTEXT_FILE_TOKENS[path] = estimate_tokens(text)
    return path


def result_stub(content, path):
    """The replacement for a compacted tool result, its size and where the original lives."""
    tokens = CONTEXT_FILE_TOKENS.get(path, estimate_tokens(content))
    return f"{STUB_PREFIX}, ~{tokens} tokens] Retrieve from {path} with read_file if needed"


WRITE_STUB_PREFIX = "[compacted file content"


def content_stub(content, path):
    """The replacement for the content of an old write_file call."""
    return f"{WRITE_STUB_PREFIX}, ~{estimate_tokens(content)} tokens] Retrieve from {path} with read_file if needed"


def admit_result(content, name, limit=RESULT_INLINE_MAX_CHARS):
    """The arrival budget. A result above the limit lands in .context in full and
    the conversation receives both ends plus the path, so nothing is cut for good."""
    if not isinstance(content, str) or len(content) <= limit:
        return content

    path = CONTEXT_FILE_BY_CONTENT.get(content)
    if path is None:
        path = save_context_file(content, name)
        CONTEXT_FILE_BY_CONTENT[content] = path

    # The tail gets the larger share, errors and results live at the end. The
    # marker names the lines in between, so the model can fetch exactly those
    head = content[:limit // 4]
    tail = content[-(limit - limit // 4):]
    first_omitted = head.count("\n") + 1
    last_omitted = len(content.splitlines()) - tail.count("\n")
    preview = (
        head
        + f"\n... [about lines {first_omitted} to {last_omitted} omitted. The full {len(content)} characters are saved at {path} inside the workspace, read any part with read_file and offset and limit] ...\n"
        + tail
    )
    # A later stub of this preview points at the full file, not at a copy of the preview
    CONTEXT_FILE_BY_CONTENT[preview] = path
    print(f"[HARNESS]: a result of {len(content)} characters exceeded the arrival budget, the full text is saved at {path}")
    return preview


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

    # A write_file call carries the whole file in its arguments. Old calls keep
    # a short note instead and the content moves to .context like a tool result
    kept_ids = {
        messages[index].get("tool_call_id")
        for index in tool_positions
        if index in protected or index > last_assistant
    }
    for message in messages:
        for tool_call in message.get("tool_calls") or []:
            function = tool_call["function"]
            if function["name"] != "write_file" or tool_call["id"] in kept_ids:
                continue
            try:
                arguments = json.loads(function["arguments"] or "{}")
            except json.JSONDecodeError:
                continue
            content = arguments.get("content")
            if not isinstance(content, str) or len(content) < MIN_RESULT_CHARS:
                continue
            if content.startswith(WRITE_STUB_PREFIX):
                continue

            path = CONTEXT_FILE_BY_CONTENT.get(content)
            if path is None:
                path = save_context_file(content, "file-content")
                CONTEXT_FILE_BY_CONTENT[content] = path
            arguments["content"] = content_stub(content, path)
            new_arguments = json.dumps(arguments)
            freed_chars += len(function["arguments"]) - len(new_arguments)
            function["arguments"] = new_arguments

    return max(0, freed_chars) // 4


SUMMARY_FOOTER = "\n\nRaw transcripts behind this summary, oldest first, saved inside the workspace. Read one back with the read_file tool if you need the original detail.\n"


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


def maybe_compact(messages, counted=(0, 0)):
    """Checked before every model call. Above the trigger old tool results
    are compacted first, only if the conversation still sits above the target
    does one summary of everything except the newest messages follow.
    Returns True when the conversation was rewritten."""
    used = conversation_tokens(messages, counted)
    if used < COMPACTION_TRIGGER_TOKENS:
        return False

    freed = compact_tool_results(messages)
    if freed:
        print(f"[HARNESS]: reversible compaction, ~{freed} tokens of tool results moved to {CONTEXT_DIR_NAME}, the stubs name the files")
        used = conversation_tokens(messages)
    if used < COMPACTION_TRIGGER_TOKENS * COMPACTION_TARGET_FRACTION:
        return bool(freed)

    split = find_split_point(messages)
    if split <= 2:
        # A single message before the cut is usually the previous summary, so skip it
        return bool(freed)

    # The raw head lands on disk first, so what the summary loses stays one
    # read_file call away. The footer lists every transcript written so far
    transcript = render_transcript(messages[1:split])
    TRANSCRIPT_PATHS.append(save_context_file(transcript, "transcript"))
    summary = summarize_transcript(transcript)
    paths = "\n".join(f"- {path}" for path in TRANSCRIPT_PATHS)
    print(f"[HARNESS]: summarization at ~{used} tokens, compacting tool results no longer frees enough, the last {RECENT_MESSAGES_KEPT} messages survive, the rest becomes a summary with the raw transcript on disk")
    summary_message = {"role": "user", "content": f"<conversation_summary>\n{summary}{SUMMARY_FOOTER}{paths}\n</conversation_summary>"}
    messages[:] = [messages[0], summary_message] + messages[split:]
    return True
# ------------------------------------------------------------


# HOOKS
# Rules that hold for every tool call sit next to the loop and not inside the
# tools. Each hook is registered for one event and optionally for one tool,
# like the matcher in Claude Code's hook settings. Every matching hook runs.
# A hook that objects returns its reason and the loop receives all of them.
# PreToolUse objections block the call, Stop objections send the model back
# to work and PostToolUse hooks only watch
HOOK_TABLE = []


def on(event, tool="*"):
    """Decorator that registers a hook for one event, "*" matches every tool."""
    def register(function):
        HOOK_TABLE.append((event, tool, function))
        return function
    return register


def run_hooks(event, tool=None, **payload):
    """The tool name decides which hooks run, the payload is what they see.
    Returns the reasons of every hook that objects, an empty list means none did."""
    objections = []
    for hook_event, matcher, function in HOOK_TABLE:
        if hook_event == event and matcher in ("*", tool):
            reason = function(**payload)
            if reason:
                objections.append(reason)
    return objections


# The paths of every file the model has seen in full, because it read the
# file or because it wrote the content itself
FILES_SEEN = set()


@on("PostToolUse", tool="read_file")
@on("PostToolUse", tool="write_file")
def remember_file(arguments, result):
    """Only a call that succeeded counts, an error showed the model nothing."""
    full_path = workspace_path(arguments.get("path", ""))
    if full_path and not result.startswith("[Error]"):
        FILES_SEEN.add(full_path)


@on("PreToolUse", tool="write_file")
def read_before_overwrite(arguments):
    """Overwriting a file the model has never seen throws away content it does
    not know about. A new file is always allowed."""
    path = arguments.get("path", "")
    full_path = workspace_path(path)
    if full_path is None or not os.path.isfile(full_path) or full_path in FILES_SEEN:
        return None
    return f"[Error]: agent_workspace/{path} already exists and you have not read it yet. Read it with read_file first, then write the complete new content"


SKILL_LOG = os.path.join(WORKSPACE_DIR, ".skills.log")


@on("PostToolUse", tool="load_skill")
def log_skill_use(arguments, result):
    """One line per loaded skill, so we can see later which skills the model really uses."""
    if result.startswith("[Error]"):
        return
    with open(SKILL_LOG, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {arguments.get('name', '')}\n")


@on("Stop")
def finish_open_tasks(messages, tool_functions, nudges):
    """Only the main agent owns a task list, a sub agent has no todo tool and
    must be free to finish. The nudge count comes from the loop, so the hook
    stays a plain function of its payload."""
    if "todo" not in tool_functions or nudges >= STOP_NUDGES_MAX:
        return None
    if not has_unfinished_todos():
        return None
    return (
        "<harness_note>\nYou stopped, but your task list still has open items:\n"
        f"{render_todos()}\n"
        "Finish them, or update their status if they are already done.\n"
        "</harness_note>"
    )
# ------------------------------------------------------------


# RUN
def run_agent_loop(messages, tools, tool_functions, indent=""):
    """One conversation round, keeps executing tool calls until the model answers in plain text.
    Returns the plan when the model signals the switch through start_implementation, otherwise None.
    The indent marks the output of a sub agent, so its work reads as nested inside the call that started it."""
    quiet_calls = 0
    stop_nudges = 0
    # What the provider counted for the last request and how many messages it covered
    counted = (0, 0)
    while True:
        # Finished jobs join the conversation before the next model call, a
        # user message after the tool results is valid for every provider
        if "bash_async" in tool_functions:
            deliver_finished_jobs(messages)

        # Measure the conversation first and compact it if it has grown too large.
        # A rewritten conversation no longer matches the provider's last count
        if maybe_compact(messages, counted):
            counted = (0, 0)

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
        # The provider counted this request exactly, system prompt and tool
        # definitions included, so the next gate starts from that number
        counted = (response.usage.prompt_tokens, len(messages)) if response.usage else (0, 0)

        message = response.choices[0].message
        finish_reason = response.choices[0].finish_reason

        # Breaking condition: anything that is not tool_calls means the model is done acting
        if finish_reason != "tool_calls":
            # The answer stays in the conversation. A human reads it on the
            # screen, a caller of delegate reads it from the last message
            answer = message.content or "(the model finished without an answer)"
            print(f"{indent}[MODEL]: {answer}")
            messages.append({"role": "assistant", "content": answer})

            # A model that answers while a job still runs is not done. The
            # loop waits for the next job instead of ending the turn
            if "bash_async" in tool_functions and pending_jobs():
                print(f"{indent}[HARNESS]: {len(pending_jobs())} job(s) still pending, waiting for the next one")
                deliver_finished_jobs(messages, block=True)
                continue

            # Stop hooks may refuse the exit, their reasons arrive as an ordinary
            # user message and the loop continues
            objections = run_hooks("Stop", messages=messages, tool_functions=tool_functions, nudges=stop_nudges)
            if objections:
                stop_nudges += 1
                print(f"{indent}[HARNESS]: stop hook, the task list still has open items")
                messages.append({"role": "user", "content": "\n".join(objections)})
                continue
            return None

        # Store the assistant message as a plain dict like every other message
        messages.append(message.model_dump(exclude_unset=True))

        round_left = ROUND_INLINE_MAX_CHARS
        for tool_call in message.tool_calls:
            function_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            if "items" in arguments:
                detail = f"{len(arguments['items'])} tasks"
            else:
                detail = arguments.get("path") or arguments.get("command") or arguments.get("name") or arguments.get("job_id") or arguments.get("prompt", "")[:80] or arguments.get("plan", "")[:80]
            print(f"{indent}[TOOL CALL]: {function_name}({detail})")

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
            # The PreToolUse hooks run first, any objection replaces the tool result
            objections = run_hooks("PreToolUse", tool=function_name, arguments=arguments)
            tool_function = tool_functions.get(function_name)
            if objections:
                result = "\n".join(objections)
                print(f"{indent}[HARNESS]: a hook blocked the call")
            elif tool_function is None:
                result = f"[Error]: the {function_name} tool is not available in this mode"
            else:
                result = tool_function(**arguments)

            # The arrival budget runs before anyone sees the result, so the hooks
            # and the model both see the size that enters the window. A result
            # gets its own limit or what the round has left, whichever is smaller
            limit = max(PREVIEW_MIN_CHARS, min(RESULT_INLINE_MAX_CHARS, round_left))
            result = admit_result(result, "tool-result", limit)
            round_left -= len(result)

            # Observers see every result the model is about to receive, a blocked call included
            run_hooks("PostToolUse", tool=function_name, arguments=arguments, result=result)

            # The task list and the diff of an edit are the tool results worth printing
            if function_name in ("todo", "edit_file"):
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
print(f"[HARNESS]: {len(SKILLS)} skills discovered, only their descriptions travel in the system prompt")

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
        # The old task list and transcripts belong to the previous task,
        # execution begins blank
        TODO_ITEMS.clear()
        TRANSCRIPT_PATHS.clear()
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
