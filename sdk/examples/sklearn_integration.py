"""Example: monitor a scikit-learn model with the DriftLens SDK.

1. In DriftLens: create a project, register a model and a metadata-only version
   whose features match the ones below, then create an API key.
2. Run:  DRIFTLENS_API_KEY=dlk_... DRIFTLENS_MODEL_VERSION_ID=1 \
         python sdk/examples/sklearn_integration.py
"""

from __future__ import annotations

import os
import time

import numpy as np
from driftlens_sdk import DriftLensClient
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

FEATURES = ["f0", "f1", "f2", "f3"]


def main() -> None:
    x, y = make_classification(n_samples=600, n_features=4, random_state=0)
    model = LogisticRegression().fit(x[:400], y[:400])
    client = DriftLensClient(
        base_url=os.environ.get("DRIFTLENS_URL", "http://localhost:8000/api/v1"),
        api_key=os.environ["DRIFTLENS_API_KEY"],
        model_version_id=int(os.environ["DRIFTLENS_MODEL_VERSION_ID"]),
        batch_size=50,
    )
    ids = []
    with client:
        for row in x[400:]:
            start = time.perf_counter()
            proba = float(model.predict_proba(row.reshape(1, -1))[0, 1])
            latency = (time.perf_counter() - start) * 1000
            ids.append(
                client.log_prediction(
                    dict(zip(FEATURES, row, strict=True)),
                    int(proba > 0.5),
                    probabilities=proba,
                    latency_ms=latency,
                )
            )
    # Ground truth often arrives later; send it when known.
    for pid, label in zip(ids, y[400:], strict=True):
        client.log_label(pid, int(label))
    print(f"sent {len(ids)} predictions; dropped={client.dropped_events}")
    print("mean label rate:", float(np.mean(y[400:])))


if __name__ == "__main__":
    main()
