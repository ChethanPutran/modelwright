# modelwright-llm

A Modelwright plugin for **teaching language models** once they can write:

- **Fine-tuning step, Method:** DPO, IPO, SimPO, ORPO and KTO (from answers someone compared), reward models, and PPO, GRPO,
  Dr. GRPO, GSPO and RLOO (from a reward for answers the model writes itself). The reward is the dataset's answer, a trained
  reward model or an AI judge.
- **Fine-tuning step, Strategy:** QLoRA, LoRA on a base model held in 4 bits.
- **Data-pipeline steps:** *Judge answers* (a language model picks the better of two) and *Filter answer pairs*.
- **Pipeline templates and samples:** Preference tuning (DPO), RLHF with PPO and Correct answers with GRPO, with Friendly
  answers, Friendly answers by reward, and Sums.

These were part of the platform before this plugin and keep their ids, so saved pipelines work as before once it is
installed. Models that were already trained load without it. Learning from example texts (SFT) with LoRA, the full model,
prompt or prefix tuning needs no plugin.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-llm   # with the other extras you use
```

It brings `bitsandbytes`, which QLoRA needs. In Docker: `PLUGINS="llm"` (Compose installs it by default, with the other
domains).
