# Harness Engineering 0 to 1

LLMs are now trained for agentic work and yet they are not agents. So what is an agent?

The textbook definition puts it this way: 

> "*An agent is anything that can be viewed as perceiving its environment through sensors and acting upon that environment through actuators.*"

A standalone LLM is a stateless mathematical function. It has no sensors to perceive an environment, no actuators to change it and no feedback loop to observe what its actions did. Therefore it cannot adjust its behavior toward a goal. Without a loop and tools the model makes a single pass, predicting the next tokens from a static input and its autonomy ends there. But if the raw capability is already in the model, how do we unleash it? This is where harness engineering enters the picture.

Harness engineering is the discipline of designing the system that feeds the model that information it needs to produce the right output. Complex tasks usually take more than one step to produce this output. When those steps are informed decisions we call it following a plan, which ultimately turns a stateless LLM into a stateful agent.

Most people do not need to build their own harness as excellent ones already exist. Still, the space is far from settled and building your own shows you how agentic AI actually breaks. Ultimately, this will help you improve your own agents.

To build the right intuition, we start with a single model call that cannot do anything and give it one new ability per script until the harness enables the agent to plan, track its progress and manage its own context. Every step is a small script you can read in one sitting, run on your own machine and break on purpose.

Most of what I learned came from the moments where an agent did something dumb and I had to work out why, so those moments are in here too. Of course this guide is opinionated, so if you find better ways to solve a particular challenge, please take it.

## How to read this guide

The guide is a chain of small Python scripts, fifteen so far. Each script is the previous one plus a single new ability and each chapter tells the story of that change, what hurt, what we added and what still hurts afterwards. You can read it front to back in an afternoon or jump to the chapter you need, because every script is complete on its own and runs without the others.

| Chapter | Script | Lines | What it adds | What still hurts |
| --- | --- | --- | --- | --- |
| [1](chapters/01_chapter_1.md) | `1_simplest_assistant.py` | 53 | A single model call | It can only talk about work |
| [2](chapters/02_chapter_2.md) | `2_simplest_assistant_with_tools.py` | 108 (+55) | A first tool, `write_file` | Every tool needs its own `if` |
| [3](chapters/03_chapter_3.md) | `3_simplest_assistant_read_file_tool_and_dispatch_pattern.py` | 149 (+41) | A second tool and a registry | One pass, results never reach the model |
| [4](chapters/04_chapter_4.md) | `4_simplest_agent_loop.py` | 162 (+13) | The agent loop | Every capability needs a hand built tool |
| [5](chapters/05_chapter_5.md) | `5_bash_agent.py` | 220 (+58) | A shell as the general purpose tool | No way to agree on a plan first |
| [6](chapters/06_chapter_6.md) | `6_plan_mode_agent.py` | 341 (+121) | Planning mode with a restricted toolset | Progress gets buried in the window |
| [7](chapters/07_chapter_7.md) | `7_todo_agent.py` | 465 (+124) | A todo tool and paced reminders | The window fills up and never shrinks |
| [8](chapters/08_chapter_8.md) | `8_compaction_agent.py` | 547 (+82) | Summarizing compaction | Summaries are one way and lose detail |
| [9](chapters/09_chapter_9.md) | `9_compaction_agent_recoverable_file_system.py` | 682 (+135) | Reversible compaction through the file system | Everything the agent knows rides in the system prompt |
| [10](chapters/10_chapter_10.md) | `10_skills_agent.py` | 754 (+72) | Skills that load on demand | One shared window for every subtask |
| [11](chapters/11_chapter_11.md) | `11_subagents_agent.py` | 805 (+51) | Sub agents with a window of their own | Rules live inside tools and loop |
| [12](chapters/12_chapter_12.md) | `12_hooks_agent.py` | 913 (+108) | Hooks on tool calls and on the end of a turn | A slow command blocks the whole loop |
| [13](chapters/13_chapter_13.md) | `13_background_agent.py` | 1046 (+133) | Asynchronous tool execution with background jobs | Every change to a file sends the whole file again |
| [14](chapters/14_chapter_14.md) | `14_edit_agent.py` | 1092 (+46) | Surgical edits with a unique match and a diff | A huge result enters whole or is cut for good |
| [15](chapters/15_chapter_15.md) | `15_context_budget_agent.py` | 1157 (+65) | Context management round two, an arrival budget, read ranges and real token counts | Every new session starts as a stranger |

Note that the same five parts reappear in every chapter. The model reasons, the loop keeps calling it, the tools act and report back, the context management decides what the model gets to see and the modes decide which tools are available. 

Each chapter grows one of these parts and leaves the others alone, so by the last chapter you can point at any line of the final script and say which part it belongs to.

```mermaid
flowchart LR
    Loop -->|keeps calling| Model
    Model -->|requests| Tools
    Tools -->|report back| Context[Context management]
    Context -->|decides what it sees| Model
    Modes -->|decide which tools exist| Tools
```

## Coming soon

One chapter is still missing and will follow soon.

- Chapter 16: Memory that outlives the session

## Setup

All scripts need Python 3.10 or newer, the OpenAI client and `python-dotenv`. By default they talk to Qwen4 running locally through Ollama, so no API key is needed. [SETUP.md](SETUP.md) shows how to install Ollama and the model. Any provider with an OpenAI compatible API works as well, by setting three values in a `.env` file.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python 1_simplest_assistant.py
```

From chapter 5 on the agent runs shell commands through `bash`, so the guide assumes Linux or macOS. On Windows the scripts run unchanged inside WSL. Patching them for a native shell is straightforward too, swap the `bash -c` call in `run_bash` for PowerShell and adapt the blacklisted patterns. Every run happens inside the `agent_workspace` folder and the safety guards in chapter 5 are a baseline for local experiments, not a real sandbox.
