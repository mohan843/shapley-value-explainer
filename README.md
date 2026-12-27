# Shapley Value Explainer

A dependency-free explainable AI toolkit that computes exact Shapley values for small black-box models. It attributes the difference between a baseline prediction and an instance prediction to individual features while fairly sharing interaction effects.

## Problem statement

Complex machine learning models can make accurate predictions without explaining how each feature contributed. Shapley values use cooperative game theory: features form coalitions, and each feature receives its average marginal contribution across every possible feature ordering. This produces locally faithful, additive explanations, including for models with feature interactions.

## Features

- Exact Shapley values by enumerating all feature coalitions.
- Works with any Python callable that maps a feature sequence to a numeric prediction.
- Explicit baseline and instance predictions.
- Memoized coalition evaluations for efficient repeated model calls.
- Additivity check: attributions sum to prediction minus baseline.
- Deterministic explanations, CLI demonstration, sample data, and unit tests.

## Technology stack

- Python 3.10+
- Standard library: `argparse`, `dataclasses`, `itertools`, and `math`
- No external runtime dependencies

## Installation

```bash
git clone https://github.com/mohan843/shapley-value-explainer.git
cd shapley-value-explainer
python -m unittest discover -s tests -v
```

## Execution

Explain the built-in interaction model:

```bash
python shapley_explainer.py
```

Use the explainer from Python:

```python
from shapley_explainer import explain

model = lambda values: 2 * values[0] + 3 * values[1]
result = explain(model, instance=[4, 5], baseline=[0, 0])
for attribution in result.attributions:
    print(attribution.feature, attribution.value)
```

Exact enumeration requires `2^n` coalition evaluations, so this implementation is intended for small feature sets. Larger models can use sampling-based approximations.

## Sample output

```text
Baseline prediction: 0.000
Prediction: 11.500
Feature 0: +4.500
Feature 1: +7.000
```

The sample input used by the CLI is stored in `data/sample_instance.csv`.

## Project structure

```text
shapley-value-explainer/
├── shapley_explainer.py
├── data/
│   └── sample_instance.csv
├── tests/
│   └── test_shapley_explainer.py
├── requirements.txt
└── README.md
```

## Future improvements

- Add permutation-sampling approximations for high-dimensional models.
- Support named features and structured tabular records.
- Add confidence intervals over sampled attributions.
- Provide waterfall and dependence-plot exports without mandatory dependencies.
- Add adapters for common model prediction interfaces.

## License

This project is released for educational and portfolio use.
