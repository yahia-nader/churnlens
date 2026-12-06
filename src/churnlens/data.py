from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_churn_data(
    n_samples: int = 2500, random_state: int = 42
) -> pd.DataFrame:
    """Create deterministic fictional telecom customer data.

    The churn label is sampled from a logistic probability model. This is
    teaching data only; it does not represent any real provider or population.
    """
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100")

    rng = np.random.default_rng(random_state)
    tenure = rng.integers(1, 73, size=n_samples)
    monthly_charges = np.clip(rng.normal(68, 22, n_samples), 18, 140)
    support_tickets = rng.poisson(1.1, n_samples)
    data_usage_gb = np.clip(rng.gamma(2.2, 18, n_samples), 0.1, 180)
    contract = rng.choice(
        ["month-to-month", "one-year", "two-year"],
        size=n_samples,
        p=[0.58, 0.25, 0.17],
    )
    payment_method = rng.choice(
        ["card", "bank-transfer", "digital-wallet"],
        size=n_samples,
        p=[0.45, 0.35, 0.20],
    )
    auto_pay = rng.choice(["yes", "no"], size=n_samples, p=[0.62, 0.38])

    # A transparent synthetic mechanism: short tenure, month-to-month plans,
    # higher charges and repeated support issues increase churn probability.
    log_odds = (
        -1.15
        - 0.025 * (tenure - 24)
        + 0.018 * (monthly_charges - 65)
        + 0.34 * support_tickets
        + 0.85 * (contract == "month-to-month")
        - 0.35 * (contract == "two-year")
        + 0.40 * (auto_pay == "no")
    )
    probability = 1 / (1 + np.exp(-log_odds))
    churn = rng.binomial(1, probability)

    return pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_charges": monthly_charges.round(2),
            "support_tickets_90d": support_tickets,
            "data_usage_gb": data_usage_gb.round(2),
            "contract_type": contract,
            "payment_method": payment_method,
            "auto_pay": auto_pay,
            "churn": churn.astype(int),
        }
    )
