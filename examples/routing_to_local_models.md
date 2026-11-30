# Routing to Local Models with RouteLLM and Ollama

Common setup: GPT-4o as the strong model, a local model as the weak one. GPT-4o
only answers the queries that need it; the rest stay on the machine.

Example: GPT-4o and a local Llama 3 8B. Needs Ollama
[installed](https://github.com/ollama/ollama?tab=readme-ov-file#ollama).

1. Run Llama 3 8B locally using Ollama:
```
ollama run llama3
```
The Ollama server now listens on `http://localhost:11434`.

Then either route in-process with the Python SDK (Option A), or launch the
OpenAI-compatible server that any OpenAI client can use (Option B).

## Option A: Python SDK

2. Create a controller with the `mf` router and the local model as the weak
   side. `mf` embeds every prompt through the endpoint named `embedding`, so
   the controller needs one:
```python
import os

from routellm.controller import Controller
from routellm.endpoints import EndpointRegistry

os.environ["OPENAI_API_KEY"] = "sk-XXXXXX"

endpoints = EndpointRegistry.from_config(
    {
        "endpoints": {
            "embedding": {
                "model": "openai/text-embedding-3-small",
                "api_key_env": "OPENAI_API_KEY",
            }
        }
    }
)

client = Controller(
    routers=["mf"],
    strong_model="gpt-4o",
    weak_model="ollama_chat/llama3",
    endpoints=endpoints,
)
```

To keep prompts on the machine, point `embedding` at a local embedding server
(`mf` expects 1536-wide vectors); see
[How a router embeds a prompt](../README.md#how-a-router-embeds-a-prompt).

3. Call `completion` (or `await client.acompletion(...)`), router and threshold
   in the `model` field:
```python
response = client.completion(
    model="router-mf-0.11593",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```
`0.11593`: the `mf` threshold that sends about 50% of Chatbot Arena queries to
the strong model ([Threshold Calibration](../README.md#threshold-calibration)).

Harder queries now go to GPT-4o, simpler ones to the local Llama 3 8B.

## Option B: Launch an OpenAI-compatible Server

2. Follow the [Quickstart](../README.md#quickstart) with `ollama_chat/llama3`
   as the `local` endpoint's `model`, and start the server with `mf`:
```
export OPENAI_API_KEY=sk-...
python -m routellm.openai_server --config quickstart.yaml --routers mf \
  --default-threshold 0.11593
```
The server listens on `http://127.0.0.1:6060`.

3. Point your OpenAI client to the RouteLLM server:
```python
import openai

client = openai.OpenAI(
  base_url="http://127.0.0.1:6060/v1",
  api_key="no_api_key"
)
...
response = client.chat.completions.create(
  model="default",
  messages=[
    {"role": "user", "content": "Hello!"}
  ]
)
```
`default`: the Quickstart config's tier, `cloud` strong, the local model weak.

Harder queries now go to GPT-4o, simpler ones to the local Llama 3 8B.
