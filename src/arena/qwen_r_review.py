"""Evaluate and run one optional Qwen R review after answer-order disagreement."""

from __future__ import annotations

import numpy as np

from arena.calibration import apply_temperature
from arena.llm_f0 import PreferenceEncoder
from arena.metrics import per_sample_log_loss
from arena.preference_agent import answer_orders_disagree, order_mean

TEMPERATURE = 1.1490141129149534
REVIEW_RUBRIC = "Check for errors that materially affect the usefulness of each response."


class QwenPairBackend:
    """Prepare one dialogue window and expose raw two-order classifier scores."""

    def __init__(self, tokenizer, predict, *, max_tokens: int):
        self.tokenizer = tokenizer
        self.predict = predict
        self.max_tokens = max_tokens

    def prepare(self, prompt, a, b, *, instruction, rubrics):
        if instruction != "Predict the human preference between the two responses.":
            raise ValueError("The Qwen R backend uses its original preference instruction")
        encoder = PreferenceEncoder(self.tokenizer, None, self.max_tokens, rubrics=rubrics)
        kept, _ = encoder.retain_turns(prompt, a, b)

        def score(rubric):
            tokens = [encoder.tokenize(kept, swap=swap, rubric=rubric) for swap in (False, True)]
            return self.predict(tokens)

        return score


def calibrated_order_mean(order_probabilities: np.ndarray) -> np.ndarray:
    return apply_temperature(np.atleast_2d(order_mean(order_probabilities)), TEMPERATURE)


class QwenRReview:
    """Replay the earlier temperature-calibrated Qwen R policy."""

    def __init__(self, tokenizer, predict, *, max_tokens: int, rubrics):
        self.backend = QwenPairBackend(tokenizer, predict, max_tokens=max_tokens)
        self.rubrics = tuple(rubrics)

    def predict_pair(self, prompt, a, b):
        """Return the calibrated baseline, the policy output, and whether it reviewed."""
        score = self.backend.prepare(
            prompt, a, b, instruction="Predict the human preference between the two responses.", rubrics=self.rubrics,
        )
        first = np.asarray(score(""), dtype=np.float64)
        per_sample_log_loss(np.zeros(2, dtype=int), first)
        base = calibrated_order_mean(first)[0]
        if not answer_orders_disagree(first):
            return base, base, False
        second = np.asarray(score(REVIEW_RUBRIC), dtype=np.float64)
        per_sample_log_loss(np.zeros(2, dtype=int), second)
        reviewed = calibrated_order_mean(second)[0]
        return base, (base + reviewed) / 2, True
