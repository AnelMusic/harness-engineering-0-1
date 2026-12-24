## Chapter 13: Asynchronous tool execution

Our loop does one thing at a time. The model asks for a tool, the tool runs, the result goes back and only then does the model get its next turn. For `ls` this may not hurt but for a dependency install the agent sits idle, although it could write the next module or read the docs in the meantime. Our harness has no way to start a command without waiting for it, no place for a result to arrive later and no rule for when a turn may end while a command is still running.

What we want is a model that starts a slow command in the background, keeps working and hears back once the command is done.

For this we need a thread that runs the command, a queue that collects the finished commands and a check in the loop that hands their results to the model before each call.

```mermaid
sequenceDiagram
    participant M as Model
    participant L as Loop
    participant T as Thread
    participant Q as Queue
    M->>L: bash_async with a slow command
    L->>T: start the command
    L-->>M: job id, at once
    M->>L: other work in the meantime
    T->>Q: job id when finished
    L->>Q: check before each model call
    Q-->>L: finished job
    L-->>M: job output as a message
    Note over L: a turn cannot end while jobs are pending
```

But what happens if the model gives its final answer while e.g. the test suite is still running? It might happily report that everything works before a single test has finished. We must make sure the harness keeps the turn open until the results are in.

The complete script is `13_background_agent.py`. It begins with two new tools. The first is `bash_async`, a twin of `bash` for slow commands. Its description tells the model when to reach for which. The second is `wait_for_job`, for the moment the model cannot go on without a result.

```python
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
```

Only the main agent gets the two tools. The harness keeps all jobs in one list and does not remember who started which. A sub agent would therefore wait at the end of its turn for jobs its caller started. Planning mode does not get them either, because a job may write files.

```diff
-RUN_TOOLS = SUBAGENT_TOOLS + [TODO_DEFINITION, DELEGATE_DEFINITION]
+RUN_TOOLS = SUBAGENT_TOOLS + [TODO_DEFINITION, DELEGATE_DEFINITION, BASH_ASYNC_DEFINITION, WAIT_FOR_JOB_DEFINITION]
```

```diff
-# The main agent is the sub agent plus the two tools that belong to the main conversation
+# The main agent is the sub agent plus the tools that belong to the main conversation
 RUN_TOOL_FUNCTIONS = {
     **SUBAGENT_TOOL_FUNCTIONS,
     "todo": todo,
     "delegate": delegate,
+    "bash_async": bash_async,
+    "wait_for_job": wait_for_job,
 }
```

Next comes the code that runs the jobs. We import `queue` and `threading` and give every job a small dictionary and a thread of its own. The thread calls the same `run_bash` as the normal tool, so the blacklist, the timeout and the output cap still apply.

The thread never touches the conversation. It stores the output and the runtime, raises the done flag and drops the job id on the queue. Only the loop adds messages to the conversation. Remember, if several threads wrote to it at once, their messages could get mixed up and we would need locks to make them take turns. This way the problem never comes up. And because a thread that crashes silently would leave the loop waiting forever, every error becomes the output of the job.

```python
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
```

Notice that `bash_async` only returns a receipt. The real output arrives later in a message of its own, or as the result of `wait_for_job` if the model asks for it. Both go through `job_report`, which also tells the model how long the job ran.

The loop now needs a way to hand finished jobs to the model. `pending_jobs` lists every job the model has not seen yet and `deliver_finished_jobs` adds the finished ones to the conversation as user messages tagged `job_finished`, the same trick the todo reminder uses.

```python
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
        messages.append({
            "role": "user",
            "content": f"<job_finished>\n{job_report(job_id)}\n</job_finished>",
        })
```

With `block=True` the function first waits for the next job to finish. Jobs that `wait_for_job` already handed over are skipped, so the model never reads the same output twice.

The loop calls it right before every model call. By then every tool call has its result, so the job message can safely go at the end. Providers reject a message that sits between a tool call and its result.

```diff
     while True:
+        # Finished jobs join the conversation before the next model call, a
+        # user message after the tool results is valid for every provider
+        if "bash_async" in tool_functions:
+            deliver_finished_jobs(messages)
+
         # Measure the conversation first and compact it if it has grown too large
```

Last comes the wait from the beginning of the chapter. It is the safety net for a model that forgets to call `wait_for_job` and it runs before the Stop hook, because a model with running work is not done. It cannot hang forever either, since every job has the same 180 second timeout as a normal command.

```diff
             messages.append({"role": "assistant", "content": answer})
+
+            # A model that answers while a job still runs is not done. The
+            # loop waits for the next job instead of ending the turn
+            if "bash_async" in tool_functions and pending_jobs():
+                print(f"{indent}[HARNESS]: {len(pending_jobs())} job(s) still pending, waiting for the next one")
+                deliver_finished_jobs(messages, block=True)
+                continue
```

One small change to the tool call line shows which job the model waits for.

```diff
-                detail = arguments.get("path") or arguments.get("command") or arguments.get("name") or arguments.get("prompt", "")[:80] or arguments.get("plan", "")[:80]
+                detail = arguments.get("path") or arguments.get("command") or arguments.get("name") or arguments.get("job_id") or arguments.get("prompt", "")[:80] or arguments.get("plan", "")[:80]
```

To see it work, run `python 13_background_agent.py` and ask for a library you do not have yet. We picked pandas and uninstalled it again afterwards.

```text
[USER]: Install pandas in the background with pip. While it installs, write a small sales.csv with ten rows of region and amount and a script sales_report.py that uses pandas to print the total amount per region. Run the script once the install is done.
[TOOL CALL]: bash_async(pip install pandas 2>&1 | tail -5)
[TOOL CALL]: load_skill(python-testing)
[TOOL CALL]: write_file(sales.csv)
[TOOL CALL]: write_file(sales_report.py)
[HARNESS]: job_1 finished, its output joins the conversation
[TOOL CALL]: bash_async(python3 -m pip install pandas 2>&1 | tail -5)
[TOOL CALL]: write_file(test_sales_report.py)
[TOOL CALL]: wait_for_job(job_2)
[TOOL CALL]: bash(python3 sales_report.py)
[...]
[MODEL]: Done. Here's what happened:

**Install** — `pip` wasn't on the PATH, so the first attempt failed. I retried with `python3 -m pip install pandas`, which succeeded (pandas 3.1.2 + numpy) and ran fully in the background while I wrote the files.
[...]
```

The model starts the install and writes `sales.csv` and `sales_report.py` while pandas downloads. The first job fails because `pip` is not on the PATH, so the model starts a second install with `python3 -m pip` and writes a test file in the meantime.

Then nothing is left to do without pandas. The model calls `wait_for_job(job_2)` and only runs the script once the install is done.


A lot is missing on purpose. A job dies with the process, the model cannot cancel it or peek at its output and the 180 second timeout still kills a long install.

The agent can now work while it waits. But look at what a job hands back. A full test run or a build log is far too big for the window and the bash cap shrinks it the only way it knows, by cutting out the middle. The next chapter puts a door in front of the window that keeps results small without losing a byte.

