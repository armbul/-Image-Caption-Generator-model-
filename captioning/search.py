"""Bounded autoregressive decoding. No model weights or image encoder required."""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Callable, Sequence

NextLogProbs = Callable[[tuple[int, ...]], Sequence[float]]


@dataclass(frozen=True)
class SearchConfig:
    vocab_size: int
    bos_id: int
    eos_id: int
    max_new_tokens: int = 20
    min_tokens: int = 0
    length_penalty: float = 0.0
    forbidden_ids: tuple[int, ...] = ()

    def __post_init__(self):
        for name in ("vocab_size", "max_new_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.min_tokens) is not int or not 0 <= self.min_tokens <= self.max_new_tokens:
            raise ValueError("min_tokens must be between 0 and max_new_tokens")
        for value in (self.bos_id, self.eos_id, *self.forbidden_ids):
            if type(value) is not int or not 0 <= value < self.vocab_size:
                raise ValueError("Token IDs must be integers within the vocabulary")
        if self.bos_id == self.eos_id:
            raise ValueError("BOS and EOS must differ")
        if self.eos_id in self.forbidden_ids:
            raise ValueError("EOS cannot be permanently forbidden")
        if (isinstance(self.length_penalty, bool) or not isinstance(self.length_penalty, Real)
                or not math.isfinite(self.length_penalty) or self.length_penalty < 0):
            raise ValueError("length_penalty must be finite and nonnegative")
        object.__setattr__(self, "forbidden_ids", tuple(self.forbidden_ids))


@dataclass(frozen=True)
class Hypothesis:
    """Generated IDs exclude BOS and include EOS when ended is true."""

    token_ids: tuple[int, ...]
    log_probability: float
    score: float
    ended: bool


def _rank(hypothesis: Hypothesis):
    return (-hypothesis.score, hypothesis.token_ids)


def _children(next_log_probs: NextLogProbs, config: SearchConfig, parent: Hypothesis):
    values = tuple(next_log_probs((config.bos_id,) + parent.token_ids))
    if len(values) != config.vocab_size:
        raise ValueError("Model output length must equal vocab_size")
    if any(isinstance(x, bool) or not isinstance(x, Real) or math.isnan(x)
           or x > 0 for x in values):
        raise ValueError("Model output must contain log probabilities, allowing negative infinity")
    peak = max(values)
    if peak == -math.inf:
        raise ValueError("Model output has no finite probability")
    log_total = peak + math.log(math.fsum(math.exp(x - peak) for x in values))
    if not math.isclose(log_total, 0.0, abs_tol=1e-6):
        raise ValueError("Model log probabilities must be normalized before constraints")
    forbidden = {config.bos_id, *config.forbidden_ids}
    if len(parent.token_ids) < config.min_tokens:
        forbidden.add(config.eos_id)
    for token_id, value in enumerate(values):
        if token_id in forbidden or value == -math.inf:
            continue
        ids = parent.token_ids + (token_id,)
        log_probability = parent.log_probability + value
        if not math.isfinite(log_probability):
            raise ValueError("Accumulated log probability exceeded floating-point range")
        inverse_penalty = math.exp(-config.length_penalty * math.log((5 + len(ids)) / 6))
        yield Hypothesis(ids, log_probability, log_probability * inverse_penalty,
                         token_id == config.eos_id)


def greedy_search(next_log_probs: NextLogProbs, config: SearchConfig) -> Hypothesis:
    """Choose the most probable allowed token at each step; stop at EOS or cap."""
    current = Hypothesis((), 0.0, 0.0, False)
    for _ in range(config.max_new_tokens):
        candidates = list(_children(next_log_probs, config, current))
        if not candidates:
            raise ValueError("No allowed finite token for greedy prefix")
        current = min(candidates, key=lambda h: (-h.log_probability, h.token_ids))
        if current.ended:
            break
    return current


def beam_search(next_log_probs: NextLogProbs, config: SearchConfig, *,
                beam_size: int = 3) -> tuple[Hypothesis, ...]:
    """Keep up to beam_size live prefixes and beam_size finished hypotheses.

    Rank their union at the token cap, retaining explicit unfinished results.
    Completed hypotheses are never expanded. No early stopping bound is assumed.
    Even beam_size=1 can differ from greedy because finished paths are retained.
    """
    if type(beam_size) is not int or beam_size < 1:
        raise ValueError("beam_size must be a positive integer")
    alive = [Hypothesis((), 0.0, 0.0, False)]
    finished: list[Hypothesis] = []
    for _ in range(config.max_new_tokens):
        candidates = [child for parent in alive
                      for child in _children(next_log_probs, config, parent)]
        finished = sorted(finished + [h for h in candidates if h.ended], key=_rank)[:beam_size]
        alive = sorted((h for h in candidates if not h.ended), key=_rank)[:beam_size]
        if not alive:
            break
    results = tuple(sorted(finished + alive, key=_rank)[:beam_size])
    if not results:
        raise ValueError("No allowed finite hypothesis")
    return results
