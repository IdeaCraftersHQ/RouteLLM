# RouteLLM Python SDK

Route in-process, without the server, through the `Controller` class.

```python
import os

from routellm.controller import Controller
from routellm.endpoints import EndpointRegistry

os.environ["OPENAI_API_KEY"] = "sk-XXXXXX"

# `mf` embeds every prompt through the endpoint named `embedding`, and the
# controller refuses to start without one.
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
    # List of routers to initialize
    routers=["mf"],
    # The pair of strong and weak models to route to (any LiteLLM model name)
    strong_model="gpt-4o",
    weak_model="ollama_chat/qwen3:8b",
    # Named endpoints: the embedding endpoint, and any model with its own base URL
    endpoints=endpoints,
    # The config for the router (best-performing config by default)
    config={"mf": {"checkpoint_path": "routellm/mf_gpt4_augmented"}},
    # Override API base and key for LLM calls
    api_base=None,
    api_key=None,
    # Display a progress bar for operations
    progress_bar=False,
)
```

The controller is not an OpenAI client. It has two completion methods, both
taking the OpenAI chat completion parameters as keyword arguments:
`completion` (sync) and `acompletion` (async). Both return a LiteLLM
`ModelResponse`, shaped like an OpenAI chat completion.

```python
response = client.completion(
    # This tells RouteLLM to use the MF router with a cost threshold of 0.11593
    model="router-mf-0.11593",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

The router and threshold can also be passed as arguments instead of in the
model name:

```python
import asyncio


async def main():
    response = await client.acompletion(
        router="mf",
        threshold=0.11593,
        messages=[{"role": "user", "content": "Hello!"}],
    )
    print(response.choices[0].message.content)


asyncio.run(main())
```

An existing OpenAI client can be kept as it is: point it at the
[server](../README.md#quickstart) instead.

`batch_calculate_win_rate` takes a `Series` of prompts and returns the win
rate of the strong model on each, as the given router scores it. Used for
offline evaluation and threshold calibration; it parallelises where the router
allows.

```python
import pandas as pd

prompts = pd.Series(
    ["What's the squareroot of 144?", "Who's the last president of the US?", "Is the sun a star?"]
)
win_rates = client.batch_calculate_win_rate(prompts=prompts, router="mf")

print(f"Calculated win rate for prompts:\n{win_rates.describe()}")
```
