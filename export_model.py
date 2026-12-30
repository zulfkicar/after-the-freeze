"""Rebuild the data-only minute-240 logistic snapshot from cached training events."""
import json
from hashlib import sha256
from pathlib import Path
from study import TRAIN, np, StandardScaler, LogisticRegression
from peer_check import sample
from replay import REV, FIELDS


def parameters():
    x, y = map(np.concatenate, zip(*(sample(name) for name in TRAIN)))
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=1, tol=1e-9, max_iter=1000).fit(scaler.transform(x), y)
    return dict(revision=REV, training=TRAIN, cutoff_minutes=240, features=FIELDS,
                mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                weights=model.coef_[0].tolist(), intercept=float(model.intercept_[0]))


if __name__ == "__main__":
    data = (json.dumps(parameters(), indent=2)+"\n").encode()
    Path("logistic.json").write_bytes(data)
    print("logistic.json SHA-256", sha256(data).hexdigest())
