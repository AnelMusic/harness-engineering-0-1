# Setup

By default every script in this guide talks to Qwen4 running on your own machine through [Ollama](https://ollama.com). No API key, no account and no cost per call. This page shows how to set that up step by step. If your machine is too small for a local model, skip to [Using an API instead](#using-an-api-instead), the scripts work with any OpenAI compatible provider.

## What you need

- macOS or Linux, since the agent runs shell commands from chapter 5 on
- Python 3.10 or newer
- About 18 GB of free GPU memory for the model, so a Mac with 32 GB or more or a graphics card with 24 GB
- About 60 GB of free disk during the setup and 29 GB afterwards

## 1. Python environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Install Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama --version
```

On a Mac the script puts the app into `/Applications`, links the `ollama` command into `/usr/local/bin` and starts the server in the background. It asks for your password at the linking step. You can also download the app from [ollama.com/download](https://ollama.com/download). This guide was tested with Ollama 0.40.24.

## 3. Download the model

We use **Qwen4-35B-A3B** in Unsloth's 3-bit quant **UD-IQ3_XXS**, a single 28.7 GB file in the end. The model has 56B parameters, of which only about 3B are active per token, so it runs fast on consumer hardware. The 3-bit version fits a 48 GB machine with room to spare. According to [Unsloth's own measurements](https://unsloth.ai/docs/models/qwen4) it scores the same on tool calling as their 4-bit quants and within half a point of the full model on their accuracy benchmark.

Unsloth ships the file in two parts and Ollama cannot pull split files from Hugging Face. So we download both parts ourselves and merge them. Run this inside the `ollama` folder of this repository.

```bash
cd ollama
BASE=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ3_XXS
curl -L -C - -O $BASE/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
curl -L -C - -O $BASE/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf
```

`-C -` resumes a download that broke off, so you can simply run the same line again. Optionally check that both parts arrived intact.

```bash
shasum -a 256 Qwen4-35B-A3B-UD-IQ3_XXS-0000*.gguf
# baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30  ...-00001-of-00002.gguf
# 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4  ...-00002-of-00002.gguf
```

The merge tool comes with llama.cpp. Download a recent build for your system from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases), for example `llama-<build>-bin-macos-arm64.tar.gz` on an Apple Silicon Mac, and unpack it. Then merge the two parts into one file.

```bash
/path/to/llama-<build>/llama-gguf-split --merge \
  Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
  Qwen4-35B-A3B-UD-IQ3_XXS.gguf
```

## 4. Register the model with Ollama

The `Modelfile` in this folder points at the merged file and fixes two things. The context window is set to 256K, because Ollama starts models with a small window and silently cuts everything beyond it. The sampling follows Unsloth's recommendation for agentic work.

```bash
ollama create qwen4-agent -f Modelfile
```

Ollama now keeps its own copy of the model, so the downloaded and merged files can go.

```bash
rm Qwen4-35B-A3B-UD-IQ3_XXS*.gguf
```

## 5. Check that it works

```bash
cd ..
python 1_simplest_assistant.py
```

Type a question and the local model should answer. Then run `ollama ps` in a second terminal. It should list `qwen4-agent` with `100% GPU` and a context of `262144`. If part of the model sits on the CPU, close other memory hungry apps.

On a Mac with 48 GB we measured about 58 tokens per second while generating and about 800 to 900 tokens per second while reading a prompt, with 18 GB of memory in use. A prompt of 241K tokens, nearly the full window, took about five minutes to read. In an agent run Ollama reuses what it has already read, so normally only the newest messages get processed.

## Using an API instead

Every script reads three values from a `.env` file in the repository root and falls back to the local model when they are missing.

| Variable | Default |
|---|---|
| `MODEL` | `qwen4-agent` |
| `CLIENT_BASE_URL` | `http://localhost:11434/v1` |
| `MODEL_API_KEY` | `ollama`, a placeholder because the OpenAI client refuses an empty key |

To use Kimi through Moonshot instead, create a `.env` like this.

```bash
MODEL=kimi-k2.6
CLIENT_BASE_URL=https://api.moonshot.ai/v1
MODEL_API_KEY=your-key-here
```

Any other provider with an OpenAI compatible endpoint works the same way. Two things to keep in mind.

- `COMPACTION_TRIGGER_TOKENS` in scripts 8 to 11 is sized for the local 256K window. Retune it to your provider's window.
- The scripts send Kimi's switch for thinking mode in `extra_body`. Ollama ignores it. If your provider rejects the field, remove the `extra_body` line from the model call.

## Troubleshooting

- **"This repository only contains sharded GGUF files"** comes from `ollama pull hf.co/unsloth/...`. Follow step 3 instead.
- **Connection refused on port 11434** means the Ollama server is not running. Start the app or run `ollama serve`.
- **The agent forgets the start of a long session** usually means the conversation outgrew the context window. Check the window with `ollama ps` and keep `COMPACTION_TRIGGER_TOKENS` well below it.
