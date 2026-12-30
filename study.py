"""Fit on Nanjing only. Write aggregate tables, never team keys."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import csv
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from replay import TRAIN, TEST, M, F, load, snapshot, outcomes

OUT = Path("results")
MODELS = ["constant", "solved", "logistic", "hazard"]


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / (name+".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def intervals(x):
    return np.column_stack([x.repeat(4, axis=0), np.tile(np.eye(4), (len(x), 1))])


def fit(x, time):
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    y = time < 4

    def train(a, b):
        return LogisticRegression(C=1, tol=1e-9, max_iter=1000).fit(a, b)

    simple, full = train(z[:, :1], y), train(z, y)
    slot = np.tile(np.arange(4), len(x))
    at_risk = slot <= time.repeat(4)
    hazard = train(intervals(z)[at_risk], (slot == time.repeat(4))[at_risk])

    def predict(rows):
        a = scaler.transform(rows)
        survive = hazard.predict_proba(intervals(a))[:, 0].reshape(-1, 4)
        return np.column_stack([np.full(len(a), y.mean()), simple.predict_proba(a[:, :1])[:, 1],
                                full.predict_proba(a)[:, 1], 1-survive.prod(axis=1)])
    return predict, full.coef_[0], int(at_risk.sum())


def evaluate():
    scores, audit, bins, predictions = [], [], [], {}
    for gap in (0, 5):
        datasets = {}
        starts = []
        for name in TRAIN + TEST:
            start, problems, events = load(name)
            starts.append(start)
            rows = snapshot(events, problems, F-gap*M)
            time, totals = outcomes(events)
            x = np.array(list(rows.values()))
            t = np.array([time[u] for u in rows])
            datasets[name] = x, t
            audit.append(dict(contest=name, date=datetime.fromtimestamp(start/1000, timezone.utc).date(),
                              split="train" if name in TRAIN else "test", gap=gap, runs=len(events),
                              **totals, eligible=len(t), positive=sum(t < 4)))
        assert starts == sorted(set(starts))
        predict, coef, risk = fit(*(np.concatenate([datasets[n][i] for n in TRAIN]) for i in (0, 1)))
        for name in TEST:
            x, t = datasets[name]
            y = (t < 4).astype(int)
            probs = predict(x)
            predictions[gap, name] = x, t, probs
            loss = ((probs-y[:, None])**2).mean(axis=0)
            scores.append(dict(contest=name, gap=gap, n=len(y), positive=y.sum(), risk_rows=risk,
                               **dict(zip(MODELS, loss)), delta=loss[2]-loss[1],
                               mean_prediction=probs[:, 2].mean()))
            for model, p in zip(MODELS, probs.T):
                for k in range(5):
                    chosen = np.minimum((5*p).astype(int), 4) == k
                    bins.append(dict(contest=name, gap=gap, model=model, lower=k/5,
                                     n=chosen.sum(), positive=y[chosen].sum(),
                                     predicted=p[chosen].mean() if chosen.any() else "",
                                     observed=y[chosen].mean() if chosen.any() else ""))
    write("scores", scores)
    write("audit", audit)
    write("calibration", bins)
    return predictions, scores, bins


if __name__ == "__main__":
    evaluate()
