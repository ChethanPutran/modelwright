"""What the evaluation metrics are called, which way is better, and which ones headline each task."""

from __future__ import annotations

# Display names, served with the data so the UI holds no copy (CLAUDE.md: backend-driven UI).
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro F1",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "weighted_f1": "Weighted F1",
    "loss": "Loss",
    "rmse": "RMSE",
    "mae": "MAE",
    "mse": "MSE",
    "r2": "R²",
    "perplexity": "Perplexity",
    "token_accuracy": "Token accuracy",
    "exact_match": "Exact match",
    "bleu": "BLEU",
    "bleu4": "BLEU-4",
    "cider": "CIDEr",
    "wer": "Word error rate",
    "cer": "Character error rate",
}
HIGHER_IS_BETTER = {
    "accuracy",
    "macro_f1",
    "macro_precision",
    "macro_recall",
    "weighted_f1",
    "r2",
    "token_accuracy",
    "exact_match",
    "bleu",
    "bleu4",
    "cider",
}
HEADLINE_METRICS = {
    "classification": ("accuracy", "macro_f1"),
    "regression": ("rmse", "r2"),
    "language_model": ("exact_match", "wer", "perplexity", "token_accuracy"),
}
TILE_METRICS = {
    "classification": ("accuracy", "macro_f1", "loss"),
    "regression": ("rmse", "mae", "r2"),
    "language_model": ("exact_match", "wer", "cer", "bleu", "bleu4", "cider", "perplexity", "token_accuracy", "loss"),
}
METRIC_DECIMALS = {"loss": 4, "perplexity": 2}
DEFAULT_DECIMALS = 3
