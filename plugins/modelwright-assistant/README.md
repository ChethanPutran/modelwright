# modelwright-assistant

A Modelwright plugin with the **chat assistant** of every screen, the Pipeline Canvas and Model Studio:

- **Explains** why a run or a step failed, and what stages and settings exist.
- **Drafts pipeline steps** for a goal, checked against the stage catalog. You accept or discard each step; the
  assistant never saves, runs or deploys anything.
- **Reads your project** through read-only tools: the stage catalog, runs, datasets, the open draft, a model graph.
- **Answers** with Claude (Anthropic API) or a model you run yourself behind an OpenAI-compatible API, such as vLLM.

What the assistant reads is sent to the model you choose. With Claude it leaves your machines, which is why the assistant
is a plugin you install on purpose.

Set the provider and its key under Settings > General > Assistant, or in `backend/.env` (`ANTHROPIC_API_KEY`, or
`ASSISTANT_PROVIDER=openai` with `ASSISTANT_BASE_URL` and `ASSISTANT_MODEL`). See "Assistant" in the user guide.

This was part of the platform before this plugin. Conversations are in the platform's database: they are kept while the
plugin is not installed and are there again once it is.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-assistant   # with the other extras you use
```

In Docker: `PLUGINS="assistant"`, with the others you use. Compose does not install it by default.
