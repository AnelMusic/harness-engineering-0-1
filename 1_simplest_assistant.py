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
