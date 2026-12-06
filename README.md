# ChurnLens

**A transparent, reproducible Python toolkit for customer churn analysis.**

ChurnLens helps analysts move from a raw customer table to a reproducible baseline churn experiment. It includes a deterministic synthetic telecom dataset, a preprocessing + modelling pipeline, evaluation metrics, a command-line interface, and tests.

> **Important:** The bundled data is synthetic. Results are demonstrations, not evidence of real-world business performance. Churn predictions should support—not replace—human review and customer research.

## Why this project exists

Many churn tutorials jump straight to model accuracy. ChurnLens makes the workflow more responsible and useful by providing:
- a repeatable synthetic dataset so anyone can run the same example;
- preprocessing inside a scikit-learn pipeline to reduce data leakage;
- metrics beyond accuracy (precision, recall, F1, ROC-AUC, PR-AUC);
- a transparent threshold parameter for turning probabilities into alerts;
- a CLI and Python API;
- tests and clear limitations.

## Quick start

Python 3.9+ is required.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -e ".[dev]"
churnlens demo --output reports
```

The command writes `reports/metrics.json` and `reports/predictions.csv`.

## Python example

```python
from churnlens import make_synthetic_churn_data, train_baseline

data = make_synthetic_churn_data(n_samples=2500, random_state=42)
result = train_baseline(data, target="churn", threshold=0.40)

print(result.metrics)
print(result.predictions.head())
```

## Dataset

`make_synthetic_churn_data()` generates fictional customer records with:
- tenure months;
- monthly charges;
- support tickets in the last 90 days;
- contract type;
- payment method;
- service usage;
- a binary churn label generated from a documented probabilistic process.

It is not copied from a real company or person.

## CLI

```bash
churnlens demo --output reports --threshold 0.40 --samples 2500
```

## Project layout

```text
src/churnlens/   library source code
tests/           automated tests
examples/        runnable example
docs/            methodology and roadmap
```

## Methodology and limitations

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md). In short:
- the dataset is synthetic and intentionally simplified;
- a random train/test split is used for a baseline, not a production deployment;
- ROC-AUC and PR-AUC are reported alongside threshold-based metrics;
- no causal claims are made;
- no protected attributes are included;
- production use would require temporal validation, calibration, drift monitoring, privacy review, fairness analysis, and domain validation.

## Contributing

Contributions are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md), open an issue before large changes, and run:

```bash
pytest
ruff check .
```

Please submit substantive, independently useful changes. Do not create artificial commits, pull requests, stars, downloads, or contributors.

## License

MIT. See [LICENSE](LICENSE).
<<<<<<< HEAD
=======


## Architecture

ChurnLens follows a modular Python project structure:

```text
churnlens/
├── src/
│   └── churnlens/
│       ├── data.py
│       ├── model.py
│       ├── cli.py
│       └── __init__.py
├── tests/
│   ├── test_data.py
│   └── test_model.py
├── examples/
│   └── basic_usage.py
├── docs/
│   ├── METHODOLOGY.md
│   └── ROADMAP.md
├── pyproject.toml
└── README.md
```

### Development

Run the test suite:

```bash
python -m pytest -v
```

Run the demonstration:

```bash
churnlens demo --output reports
```

## Project Status

ChurnLens is an educational open-source project under active development. Contributions, bug reports, and suggestions are welcome.

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Synthetic Telecom Data] --> B[Data Validation]
    B --> C[Preprocessing]
    C --> D[Train-Test Split]
    D --> E[Logistic Regression]
    E --> F[Churn Predictions]
    F --> G[Model Evaluation]
    G --> H[Metrics and Reports]
```
>>>>>>> origin/main
