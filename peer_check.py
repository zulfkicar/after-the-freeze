"""Exploratory comparison fixed after seeing the original evaluation.
Reuse Nanjing train and the same three test sites at minute 240 only.
Training-standardized L2 logistic C=1, no tuning or model selection.
Compare solved, solved + activity, solved + peers, solved + both.
Exclude remaining in all four. Report site and equal-site Brier beside
the archived original logistic score. Contrast both versus activity.
"""
from study import TRAIN, TEST, F, OUT, StandardScaler, LogisticRegression, np, csv
from replay import FIELDS, load, snapshot, outcomes

ACTIVITY = ["attempts", "idle_min", "recent", "open_problems", "recent_open_runs"]
PEERS = ["easiest_left", "easiest_open"]
GROUPS = [["solved"] + extra for extra in ([], ACTIVITY, PEERS, ACTIVITY + PEERS)]


def sample(name):
    _, problems, events = load(name)
    rows = snapshot(events, problems, F)
    times, _ = outcomes(events)
    return np.array(list(rows.values())), np.array([times[u] < 4 for u in rows])


def compare():
    x, y = map(np.concatenate, zip(*(sample(n) for n in TRAIN)))
    sites = [sample(n) for n in TEST]
    scores = []
    for fields in GROUPS:
        idx = [FIELDS.index(f) for f in fields]
        scale = StandardScaler().fit(x[:, idx])
        model = LogisticRegression(C=1, tol=1e-9, max_iter=1000)
        model.fit(scale.transform(x[:, idx]), y)
        scores.append([np.mean((model.predict_proba(scale.transform(a[:, idx]))[:, 1]-b)**2)
                       for a, b in sites])
    with (OUT/"scores.csv").open() as f:
        original = {r["contest"]: float(r["logistic"]) for r in csv.DictReader(f) if r["gap"] == "0"}
    scores.append([original[n] for n in TEST])
    return np.vstack([np.transpose(scores), np.mean(scores, axis=1)])


def table():
    print("Site           Solved  +Activity    +Peers     +Both  Original")
    for name, row in zip([n.split("-")[1].title() for n in TEST] + ["Macro"], compare()):
        print(f"{name:12}" + "".join(f"{v:10.6f}" for v in row))


if __name__ == "__main__":
    table()
