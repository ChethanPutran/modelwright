# modelwright-automations

A Modelwright plugin with **automations** (the Automations screen): rules that fire on a trigger, check conditions and run
actions.

- **Triggers:** a schedule, a finished run, a new version of a dataset, a run that missed its target, drift of a
  deployment, or a change of what its model was made from.
- **Conditions,** such as "no run of this pipeline is active" or "the dataset passes its quality checks".
- **Actions:** start a saved pipeline, promote its model if it is better, notify.
- **Templates** for the common ones, "Run now", and the history of what fired.

The server checks the triggers once a minute. Without the plugin nothing fires: the automations are kept, and the server's
log says how many enabled ones are waiting.

This was part of the platform before this plugin.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-automations   # with the other extras you use
```

In Docker: `PLUGINS="automations"` (Compose installs it by default).
