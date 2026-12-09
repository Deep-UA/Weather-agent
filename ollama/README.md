# Local model tags

Ollama's OpenAI-compatible endpoint (`/v1`), which PydanticAI uses, ignores `num_ctx` in a request and
runs models with a 4096-token context. That is too small for the agent's instructions, tool definitions
and a forecast, and Ollama cuts the prompt without an error. Each Modelfile here builds a `weather-*` tag
with a 16k context; the profiles in `src/weather_agent/model.py` use those tags.

Create or refresh the tags after pulling the base models (they share the base model's weights, so they
take no extra disk space):

```sh
ollama pull qwen3:4b && ollama pull ibm/granite4.2:8b && ollama pull gemma4:26b
for f in ollama/*.Modelfile; do ollama create "weather-$(basename "$f" .Modelfile | sed 's/-\([^-]*\)$/:\1/')" -f "$f"; done
```

`ollama ps` shows the context a loaded model actually runs with (the `CONTEXT` column).
