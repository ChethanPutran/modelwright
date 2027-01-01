"""Preference and reinforcement learning (the llm plugin): the objectives against values worked out by hand,
and every method end to end on a two-layer model built from a config (nothing is downloaded)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from modelwright_llm import data, losses
from modelwright_llm.judge import Judge
from modelwright_llm.models import REWARD_FILE
from modelwright_llm.rewards import RewardModel, final_answer, same_answer

from backend.core.engines.ml.runtime.hooks import RunHooks
from backend.core.engines.ml.runtime.records import CorpusError
from backend.core.engines.ml.training.finetuning_methods import (
    AlignmentParams,
    AlignmentSettings,
    methods_of,
    train_with_method,
)

WORDS = ["yes", "no", "good", "bad", "red", "blue", "what", "colour", "is", "it", "Yes", "No", "A", "B", "1", "2", "3"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> str:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    folder = tmp_path_factory.mktemp("tiny")
    vocab = {w: i for i, w in enumerate(["<pad>", "<eos>", "<unk>", *WORDS])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    ).save_pretrained(folder)
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=len(vocab), n_positions=128, n_embd=32, n_layer=2, n_head=2, bos_token_id=1, eos_token_id=1
    )
    GPT2LMHeadModel(config).save_pretrained(folder)
    return str(folder)


def _write(path: Path, rows: list[dict[str, Any]]) -> str:
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return str(path)


def _params(tmp_path: Path, model: str, dataset: str, method: str, **changes: Any) -> AlignmentParams:
    own = {k: changes.pop(k) for k in list(changes) if k in AlignmentSettings.model_fields}
    settings = AlignmentSettings.model_validate({"method": method, "max_new_tokens": 4, "num_generations": 4, **own})
    return AlignmentParams(
        dataset_path=dataset,
        output_dir=str(tmp_path / "out"),
        settings=settings,
        model_name=model,
        device="cpu",
        **{"max_steps": 3, "batch_size": 2, "max_length": 32, "learning_rate": 1e-2, **changes},
    )


PAIRS = [{"prompt": "what colour is it", "chosen": "red", "rejected": "blue"} for _ in range(8)]
QUESTIONS = [{"prompt": "is it good", "answer": "yes"} for _ in range(4)]


# -- objectives ---------------------------------------------------------------------------------------------------


def test_preference_losses_match_their_formulas() -> None:
    margin, ref = torch.tensor([2.0]), torch.tensor([0.5])
    assert losses.dpo_loss(margin, ref, 0.1).item() == pytest.approx(math.log(1 + math.exp(-0.15)))
    assert losses.ipo_loss(margin, ref, 0.5).item() == pytest.approx((1.5 - 1) ** 2)
    assert losses.simpo_loss(margin, 2.0, 0.5).item() == pytest.approx(math.log(1 + math.exp(-3.5)))
    chosen, rejected = torch.tensor([math.log(0.5)]), torch.tensor([math.log(0.2)])  # odds 1 and 0.25: ratio 4
    assert losses.orpo_loss(chosen, rejected, 0.1).item() == pytest.approx(-math.log(0.5) + 0.1 * math.log(1.25))


def test_kto_rewards_a_likelier_good_answer_and_an_unlikelier_bad_one() -> None:
    zero = torch.tensor(0.0)
    good, bad = torch.tensor([True]), torch.tensor([False])
    up, down = torch.tensor([3.0]), torch.tensor([-3.0])
    assert losses.kto_loss(up, good, zero, 1.0).item() == pytest.approx(1 - 1 / (1 + math.exp(-3)))
    assert losses.kto_loss(down, bad, zero, 1.0) == losses.kto_loss(up, good, zero, 1.0)
    assert losses.kto_loss(down, good, zero, 1.0) > losses.kto_loss(up, good, zero, 1.0)


def test_group_advantages_compare_answers_of_one_prompt_only() -> None:
    rewards = torch.tensor([1.0, 0.0, 5.0, 5.0])
    assert losses.group_advantages(rewards, 2, "grpo").tolist() == pytest.approx([1, -1, 0, 0], abs=1e-4)
    assert losses.group_advantages(rewards, 2, "dr_grpo").tolist() == [0.5, -0.5, 0, 0]
    assert losses.group_advantages(rewards, 2, "rloo").tolist() == [1, -1, 0, 0]  # minus the other answer's reward


def test_group_losses_at_the_start_of_an_update() -> None:
    """With an unchanged policy every ratio is 1, so each loss is minus the advantage, weighted by its own rule."""
    logp = torch.tensor([[-1.0, -2.0], [-1.0, 0.0]])
    mask, advantage = torch.tensor([[1.0, 1.0], [1.0, 0.0]]), torch.tensor([1.0, -3.0])
    found = {m: losses.group_loss(m, logp, logp, mask, advantage, 0.2, 4).item() for m in methods_of("rollout")[1:]}
    assert found == pytest.approx({"grpo": 1.0, "gspo": 1.0, "dr_grpo": (-2 + 3) / 4 / 2, "rloo": (3 - 3) / 2})


def test_clipping_and_kl() -> None:
    advantage = torch.tensor([1.0, -1.0])
    assert losses.clipped_objective(torch.tensor([2.0, 0.1]), advantage, 0.2).tolist() == pytest.approx([-1.2, 0.8])
    logp, mask = torch.tensor([[-1.0, -9.0]]), torch.tensor([[1.0, 0.0]])
    assert losses.reference_kl(logp, logp, mask).item() == 0
    assert losses.reference_kl(logp, logp - 1, mask).item() == pytest.approx(math.exp(-1))


def test_advantages_carry_the_last_reward_back() -> None:
    rewards, mask = torch.tensor([[0.0, 1.0, 0.0]]), torch.tensor([[1.0, 1.0, 0.0]])
    values = torch.tensor([[0.2, 0.6, 7.0]])  # the last one is padding and must not count
    advantage, returns = losses.advantages_and_returns(rewards, values, mask, lam=0.5)
    assert advantage[0].tolist() == pytest.approx([0.6 - 0.2 + 0.5 * 0.4, 0.4, 0])
    assert returns[0].tolist() == pytest.approx([0.8, 1.0, 0])


# -- data and rewards ---------------------------------------------------------------------------------------------


def test_pairs_read_texts_and_chat_messages() -> None:
    chat = {"chosen": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], "rejected": "b"}
    same = {"prompt": "q", "chosen": "a", "rejected": "a"}
    assert data.pairs([chat, same]) == [data.Pair("q", "a", "b")]
    with pytest.raises(CorpusError, match="chosen"):
        data.pairs([same])


def test_kto_takes_labels_or_pairs() -> None:
    rows = [{"prompt": "q", "completion": "a", "label": "True"}, {"prompt": "q", "completion": "b", "label": 0}]
    assert [r.good for r in data.judged(rows)] == [True, False]
    assert [r.good for r in data.judged(PAIRS[:1])] == [True, False]
    with pytest.raises(CorpusError, match="good and bad"):
        data.judged(rows[:1])


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("so 3 + 4 = 7", "7"),
        ("steps 12\n#### 1,200", "1,200"),
        (r"thus \boxed{5} (of 9)", "5"),
        ("It is\nParis", "Paris"),
    ],
)
def test_the_final_answer_of_a_solution(text: str, answer: str) -> None:
    assert final_answer(text) == answer


def test_answers_match_by_value() -> None:
    assert same_answer("the total is 1200.0", "#### 1,200") and same_answer("paris.", "Paris")
    assert not same_answer("7", "8") and not same_answer("", "")


# -- training -----------------------------------------------------------------------------------------------------


def _weights(folder: str) -> torch.Tensor:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(folder)
    return torch.cat([p.flatten() for p in model.parameters()])


@pytest.mark.parametrize("method", [m for m in methods_of("preference") if m != "reward_model"])
def test_a_preference_method_learns_the_chosen_answer(tmp_path: Path, tiny: str, method: str) -> None:
    dataset = _write(tmp_path / "d.jsonl", PAIRS)
    result = train_with_method(_params(tmp_path, tiny, dataset, method, num_epochs=3, max_steps=12, strategy="full"))
    assert result["method"] == method and result["metrics"]["steps"] == 12
    assert result["history"][-1]["loss"] < result["history"][0]["loss"]
    assert result["metrics"]["eval_accuracy"] == 1.0
    assert not torch.equal(_weights(result["model_path"]), _weights(tiny))


@pytest.mark.parametrize("method", methods_of("rollout"))
@pytest.mark.parametrize("strategy", ["lora", "full"])
def test_a_rollout_method_trains_and_saves_a_model(tmp_path: Path, tiny: str, method: str, strategy: str) -> None:
    dataset = _write(tmp_path / "d.jsonl", QUESTIONS)
    params = _params(tmp_path, tiny, dataset, method, strategy=strategy, update_epochs=2, method_beta=0.05)
    result = train_with_method(params)
    metrics = result["metrics"]
    assert metrics["steps"] == 2 and 0 <= metrics["reward_mean"] <= 1  # 4 prompts, 2 at a time, one epoch
    assert all(math.isfinite(e["loss"]) and e["kl"] >= 0 for e in result["history"])
    assert result["samples"] and _weights(result["model_path"]).isfinite().all()


def test_grpo_makes_the_rewarded_answer_more_likely(tmp_path: Path, tiny: str) -> None:
    dataset = _write(tmp_path / "d.jsonl", QUESTIONS)
    changes: dict[str, Any] = {"num_generations": 32, "max_new_tokens": 1, "num_epochs": 30, "max_steps": 40}
    result = train_with_method(_params(tmp_path, tiny, dataset, "grpo", strategy="full", learning_rate=3e-3, **changes))
    assert result["metrics"]["reward_mean"] > max(0.5, result["metrics"]["reward_first"])


def test_a_reward_model_is_trained_then_drives_ppo(tmp_path: Path, tiny: str) -> None:
    dataset = _write(tmp_path / "pairs.jsonl", PAIRS)
    trained = train_with_method(_params(tmp_path / "rm", tiny, dataset, "reward_model", num_epochs=4, max_steps=15))
    folder = trained["reward_model_path"]
    assert "model_path" not in trained and (Path(folder) / REWARD_FILE).is_file()
    good, bad = RewardModel(folder, 32, 4, "cpu")([data.Prompt("what colour is it")] * 2, ["red", "blue"])
    assert good > bad
    questions = _write(tmp_path / "q.jsonl", [{"prompt": "what colour is it"}] * 2)
    result = train_with_method(
        _params(tmp_path, tiny, questions, "ppo", reward_source="reward_model", reward_model=folder)
    )
    assert result["metrics"]["steps"] == 1 and result["model_path"]


def test_an_ai_judge_rates_and_compares(tmp_path: Path, tiny: str) -> None:
    judge = Judge(tiny, "good", device="cpu")
    first, second = judge.compare(["is it good"], ["yes"], ["no"])[0], judge.compare(["is it good"], ["no"], ["yes"])[0]
    assert first + second == pytest.approx(1)  # asked in both orders, so the position cannot matter
    questions = _write(tmp_path / "q.jsonl", [{"prompt": "is it good"}] * 2)
    result = train_with_method(_params(tmp_path, tiny, questions, "grpo", reward_source="ai_judge", judge_model=tiny))
    assert 0 <= result["metrics"]["reward_mean"] <= 1


def test_stop_keeps_the_model_so_far(tmp_path: Path, tiny: str) -> None:
    dataset, seen = _write(tmp_path / "d.jsonl", PAIRS), []
    hooks = RunHooks(
        report=lambda p, m, x: seen.append(x.get("step")), control=lambda: "stopped" if 1 in seen else None
    )
    result = train_with_method(_params(tmp_path, tiny, dataset, "simpo", max_steps=3), hooks)
    assert result["stopped_early"] and result["metrics"]["steps"] == 1 and Path(result["model_path"]).is_dir()


def test_mistakes_are_explained(tmp_path: Path, tiny: str) -> None:
    questions = _write(tmp_path / "q.jsonl", QUESTIONS)
    with pytest.raises(ValueError, match="at least 2"):
        train_with_method(_params(tmp_path, tiny, questions, "grpo", num_generations=1))
    with pytest.raises(ValueError, match="No reward model"):
        train_with_method(_params(tmp_path, tiny, questions, "ppo", reward_source="reward_model"))
    with pytest.raises(ValueError, match="not a reward model"):
        train_with_method(_params(tmp_path, tiny, questions, "ppo", reward_source="reward_model", reward_model=tiny))


def test_the_plugin_brings_the_evaluation_steps_judge() -> None:
    from backend.core.engines.ml.evaluation.judges import JUDGES

    assert "language_model" in list(JUDGES)
    assert JUDGES.get("language_model").create is Judge
