"""Model-independent prompts and review policy for pairwise preference scoring."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

SWAP = [1, 0, 2]
TOPIC_RUBRICS = ("code", "math", "transform", "creative")
POLICIES = ("original", "generic_review", "topic_review")
ProbabilityVector = NDArray[np.float64]
PreparedScorer = Callable[[str], ArrayLike]


class PairBackend(Protocol):
    def prepare(
        self, prompt: str, a: str, b: str, *, instruction: str, rubrics: tuple[str, ...]
    ) -> PreparedScorer:
        """Keep one dialogue window and return a scorer for each prepared rubric.

        Its two probability rows must use [A, B, tie] in the given order and
        again in the swapped order, before restoring the second row's names.
        """
        ...


def answer_orders_disagree(order_probabilities: NDArray) -> NDArray:
    """Compare winner sets so exact ties also respect answer swaps."""
    ab, ba = order_probabilities[..., 0, :], order_probabilities[..., 1, SWAP]
    return np.any((ab == ab.max(axis=-1, keepdims=True))
                  != (ba == ba.max(axis=-1, keepdims=True)), axis=-1)


def order_mean(order_probabilities: NDArray) -> NDArray:
    return (order_probabilities[..., 0, :] + order_probabilities[..., 1, SWAP]) / 2


@dataclass(frozen=True)
class AgentPrediction:
    probabilities: ProbabilityVector
    disagreed: bool
    review_rubric: str | None = None


class PreferenceAgent:
    def __init__(self, backend: PairBackend, config: Mapping, topic_router=None):
        self.backend = backend
        self.instruction = config["instruction"]
        self.rubrics = dict(config["rubrics"])
        self.default_policy = config["default_policy"]
        self.review_weight = float(config["review_weight"])
        self.topic_router = topic_router
        if self.default_policy not in POLICIES or not 0 <= self.review_weight <= 1:
            raise ValueError("Invalid preference policy or review weight")
        if self.default_policy == "topic_review" and topic_router is None:
            raise ValueError("Topic review requires an audited topic router")
        required = ("original", "material_errors", *TOPIC_RUBRICS)
        if any(key not in self.rubrics for key in required) or self.rubrics["original"] != "":
            raise ValueError("Provide the original prompt and all supported review rubrics")

    def _first_pass(self, prompt, a, b):
        score = self.backend.prepare(
            prompt, a, b, instruction=self.instruction, rubrics=tuple(self.rubrics.values())
        )
        first = self._score(score, "original")
        return score, order_mean(first), bool(answer_orders_disagree(first))

    def _score(self, score, rubric):
        p = np.asarray(score(self.rubrics[rubric]), dtype=np.float64)
        if (p.shape != (2, 3) or not np.isfinite(p).all() or (p < 0).any()
                or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-6)):
            raise ValueError("A backend must return two valid [A, B, tie] probability rows")
        return p

    def _choose_review(self, prompt):
        topic = self.topic_router(prompt) if self.topic_router is not None else None
        return topic if topic in TOPIC_RUBRICS else "material_errors"

    def _review(self, score, first, rubric):
        review = order_mean(self._score(score, rubric))
        return AgentPrediction((1 - self.review_weight) * first + self.review_weight * review, True, rubric)

    def predict(self, prompt: str, a: str, b: str, *, policy: str | None = None) -> AgentPrediction:
        """Score with the frozen policy, making at most one review call."""
        policy = self.default_policy if policy is None else policy
        if policy not in POLICIES:
            raise ValueError(f"Unknown preference policy: {policy}")
        if policy == "topic_review" and self.topic_router is None:
            raise ValueError("Topic review requires an audited topic router")
        score, first, disagreed = self._first_pass(prompt, a, b)
        if not disagreed or policy == "original":
            return AgentPrediction(first, disagreed)
        rubric = self._choose_review(prompt) if policy == "topic_review" else "material_errors"
        return self._review(score, first, rubric)

    def compare(self, prompt: str, a: str, b: str) -> dict[str, AgentPrediction]:
        """Share the first pass and dialogue window across all evaluation arms."""
        score, first, disagreed = self._first_pass(prompt, a, b)
        base = AgentPrediction(first, disagreed)
        generic = self._review(score, first, "material_errors") if disagreed else base
        arms = {"original": base, "generic_review": generic}
        if self.topic_router is not None:
            rubric = self._choose_review(prompt) if disagreed else "material_errors"
            arms["topic_review"] = generic if rubric == "material_errors" else self._review(score, first, rubric)
        return arms
