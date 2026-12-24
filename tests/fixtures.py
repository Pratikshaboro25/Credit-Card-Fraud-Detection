"""Synthetic data with the real schema, for TESTS ONLY (never used for reported results)."""

import numpy as np
import pandas as pd

from fraudlens import config as C


def fake_transactions(n: int = 6000, fraud_rate: float = 0.02, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    v = rng.normal(size=(n, 28))
    v[:, 13] -= 3 * y          # make V14 informative
    v[:, 9] -= 2 * y
    df = pd.DataFrame(v, columns=C.V_COLS)
    df.insert(0, "Time", np.sort(rng.uniform(0, 172_792, n)).round())
    df["Amount"] = np.round(rng.lognormal(3, 1.2, n), 2)
    df["Class"] = y
    return df[C.RAW_COLS]
