"""Exact Shapley-value feature attribution for small black-box models."""
from __future__ import annotations

import argparse
import itertools
import math
from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass(frozen=True)
class Attribution:
    feature: int
    value: float

@dataclass(frozen=True)
class Explanation:
    baseline_prediction: float
    prediction: float
    attributions: tuple[Attribution, ...]


def explain(
    model: Callable[[Sequence[float]], float],
    instance: Sequence[float],
    baseline: Sequence[float],
) -> Explanation:
    """Compute exact Shapley attributions by enumerating all feature coalitions."""
    if len(instance) != len(baseline) or not instance:
        raise ValueError("instance and baseline must be non-empty and equally sized")
    n = len(instance)
    baseline = tuple(float(value) for value in baseline)
    instance = tuple(float(value) for value in instance)
    cache: dict[frozenset[int], float] = {}

    def coalition_value(coalition: frozenset[int]) -> float:
        if coalition not in cache:
            values = [instance[i] if i in coalition else baseline[i] for i in range(n)]
            cache[coalition] = float(model(values))
        return cache[coalition]

    factorial = math.factorial
    attributions = []
    for feature in range(n):
        contribution = 0.0
        others = [index for index in range(n) if index != feature]
        for size in range(n):
            weight = factorial(size) * factorial(n - size - 1) / factorial(n)
            for subset in itertools.combinations(others, size):
                before = frozenset(subset)
                after = before | {feature}
                contribution += weight * (coalition_value(after) - coalition_value(before))
        attributions.append(Attribution(feature, contribution))
    return Explanation(coalition_value(frozenset()), coalition_value(frozenset(range(n))), tuple(attributions))


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain a model prediction with exact Shapley values")
    parser.parse_args()
    model = lambda values: 0.5 * values[0] + 2.0 * values[1] + values[0] * values[1]
    result = explain(model, [3, 2], [0, 0])
    print(f"Baseline prediction: {result.baseline_prediction:.3f}")
    print(f"Prediction: {result.prediction:.3f}")
    for attribution in result.attributions:
        print(f"Feature {attribution.feature}: {attribution.value:+.3f}")


if __name__ == "__main__":
    main()
