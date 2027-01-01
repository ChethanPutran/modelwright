"""The plugin's entry point (group ``modelwright.plugins``): fine-tuning methods that learn from preferences and rewards,
QLoRA, the data steps that judge and filter answer pairs, and their templates and samples, under the ids they had in the
core (D27 §7)."""

from __future__ import annotations

from backend.core.features.plugins.context import PluginContext
from modelwright_llm.benchmarks import BENCHMARKS
from modelwright_llm.judge import JUDGE
from modelwright_llm.methods import METHODS
from modelwright_llm.pipelines import PIPELINE_TEMPLATES
from modelwright_llm.qlora import QLORA
from modelwright_llm.samples import SAMPLES
from modelwright_llm.steps import STEPS


def register(context: PluginContext) -> None:
    for method in METHODS:
        context.register_finetuning_method(method)
    context.register_finetuning_strategy(QLORA)
    context.register_judge(JUDGE)
    for benchmark in BENCHMARKS:
        context.register_benchmark(benchmark)
    for step in STEPS:
        context.register_data_step(step)
    context.register_content(pipeline_templates=PIPELINE_TEMPLATES, samples=SAMPLES)
