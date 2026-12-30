"""Offline, single-snapshot production exercise. No team keys in printed output."""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from replay import AC, CE, FIELDS, TEST, F, M, source, load, outcomes, snapshot

MODEL_SHA = "55a36f3a3cf71e82d04278f9aecb97e5df124ec682799dece702837ef124119b"
SITES = {n.split("-")[1]: n for n in TEST}
RULES = ("model", "solved", "recent", "random")


def forecast(x):
    data = Path(__file__).with_name("logistic.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != MODEL_SHA:
        raise RuntimeError("Unexpected logistic.json checksum.")
    model = json.loads(data)
    if model["features"] != FIELDS:
        raise RuntimeError("Unexpected feature order.")
    z = (x-model["mean"])/model["scale"]
    logit = z @ model["weights"] + model["intercept"]
    return 1 / (1 + np.exp(-np.clip(logit, -700, 700)))


def demo():
    """Small fictitious prefix for trying the interface without contest files."""
    config = dict(start_time=0, end_time=18000, frozen_time=3600, penalty=1200,
                  problems=[{"id": str(i)} for i in range(13)])
    runs = []
    for u in range(16):
        for j in range(2 + u % 5):
            runs.append(dict(id=str(len(runs)), team_id=str(u), problem_id=str(j),
                             timestamp=(20 + u + 30*j)*M, status=AC))
        for j in range(u % 4):
            runs.append(dict(id=str(len(runs)), team_id=str(u), problem_id="6",
                             timestamp=(211 + u + 4*j)*M, status="WRONG_ANSWER"))
    return config, runs


def prefix(config, records):
    """Discard the suffix before reading its team, problem or verdict."""
    factor = 1000 if config["start_time"] < 10**11 else 1
    problems = {p["id"] for p in config["problems"]}
    if ((config["end_time"]-config["start_time"])*factor != 300*M
            or config["frozen_time"] != 3600 or config["penalty"] != 1200
            or len(problems) != 13 or len(config["problems"]) != 13):
        raise ValueError("Expected a five-hour, 13-problem contest with a one-hour freeze.")
    events = []
    for r in records:
        t = r["timestamp"]
        if type(t) is not int or t < 0:
            raise ValueError("Use elapsed milliseconds.")
        if t >= F:
            continue
        p, s = r["problem_id"], r["status"]
        if p not in problems or s not in {AC, CE, "WRONG_ANSWER", "RUNTIME_ERROR", "REJECTED",
                                        "TIME_LIMIT_EXCEEDED", "NO_OUTPUT"}:
            raise ValueError("Unknown problem or unresolved verdict.")
        events.append((t, str(r["id"]), r["team_id"], p, s))
    if not events or len({e[1] for e in events}) != len(events):
        raise ValueError("Need nonempty prefix with distinct run IDs.")
    return problems, events


def select(config, records):
    problems, events = prefix(config, records)
    # Stable sort uses input order for simultaneous submissions. The row pointer
    # indexes the chronological prefix only, even if the full file is shuffled.
    first = {}
    for i, e in enumerate(sorted(events, key=lambda e: e[0]), 1):
        first.setdefault(e[2], i)
    rows = snapshot(events, problems, F)
    x = np.array([rows[u] for u in first])
    scores = dict(model=forecast(x), solved=x[:, FIELDS.index("solved")],
                  recent=x[:, FIELDS.index("recent_open_runs")], random=np.zeros(len(x)))
    return first, scores


def archived(site):
    name = SITES[site]
    return select(source(name, "config"), source(name, "run"))


def reveal(site, first):
    times, _ = outcomes(load(SITES[site])[2])
    return np.array([times[u] < 4 for u in first])


def picks(scores, k):
    return np.argsort(-scores["model"], kind="stable")[:k]


def show(first, scores, k=10, hits=None):
    chosen = picks(scores, k)
    rows = list(first.values())
    print("04:00:00 elapsed | [00:00, 04:00) | recent = last 30 min on open problems")
    print("Team   First run   Solved   Recent   Forecast" + ("   New solve" if hits is not None else ""))
    for i in chosen:
        result = "" if hits is None else ("        yes" if hits[i] else "         no")
        print(f"T{i+1:03}   {rows[i]:9}   {scores['solved'][i]:6.0f}   {scores['recent'][i]:6.0f}"
              f"   {scores['model'][i]:8.1%}{result}")
    if hits is not None:
        print(f"[04:00, 05:00)  {hits[chosen].sum()}/{len(chosen)} selected teams added a solve.")


def expected(score, hits, k):
    boundary = np.sort(score)[-k]
    above, tied = score > boundary, score == boundary
    return float(hits[above].sum() + (k-above.sum())*hits[tied].mean())


def report():
    rows = []
    for site in SITES:
        first, scores = archived(site)
        hits = reveal(site, first)
        for k in (5, 10, 20):
            for rule in RULES:
                h = expected(scores[rule], hits, k)
                rows.append(dict(site=site, capacity=k, rule=rule, eligible=len(first),
                                 positives=int(hits.sum()), slots=k, hits=h, wasted=k-h,
                                 coverage=h/hits.sum()))
    for k in (5, 10, 20):
        for rule in RULES:
            group = [r for r in rows if r["site"] != "pooled" and r["capacity"] == k and r["rule"] == rule]
            totals = {f: sum(r[f] for r in group) for f in ("eligible","positives","slots","hits","wasted")}
            rows.append(dict(site="pooled", capacity=k, rule=rule, **totals,
                             coverage=totals["hits"]/totals["positives"]))
    return rows


def summary(rows):
    print("Expected hits / slots     model    solved    recent    random    positives")
    for site in [*SITES, "pooled"]:
        for k in ((5, 10, 20) if site == "pooled" else (10,)):
            group = [r for r in rows if r["site"] == site and r["capacity"] == k]
            print(f"{site:10} {group[0]['slots']:3} slots " +
                  "".join(f"{r['hits']:10.2f}" for r in group) + f"{group[0]['positives']:10}")


def local_folder(value):
    if "://" in value or value.startswith(("//", "\\\\")):
        raise argparse.ArgumentTypeError("Use a local folder.")
    return Path(value)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="action", required=True)
    for action in ("pick", "reveal"):
        sub = cmd.add_parser(action)
        sub.add_argument("site", choices=SITES)
        sub.add_argument("-k", type=int, choices=(5, 10, 20), default=10)
    for action in ("prefix", "clics"):
        cmd.add_parser(action).add_argument("folder", type=local_folder)
    cmd.add_parser("report")
    cmd.add_parser("demo")
    args = cli.parse_args()
    if args.action == "demo":
        print("Synthetic example | 16 fictitious teams")
        show(*select(*demo()))
    elif args.action == "report":
        from study import write
        results = report()
        write("watchlist", results)
        summary(results)
    elif args.action in ("prefix", "clics"):
        try:
            if args.action == "clics":
                import clics
                config, records, skipped = clics.read(args.folder)
                print(f"Pending at 04:00 or missing judgement: {skipped} omitted")
                if not records:
                    cli.error("No resolved pre-freeze submissions.")
                show(*select(config, records))
            else:
                show(*select(*(json.loads((args.folder/f).read_bytes()) for f in ("config.json", "run.json"))))
        except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError):
            cli.error("Check local files, format, contest settings and unique completed verdicts.")
    else:
        first, scores = archived(args.site)
        print(args.site.title(), "| archived replay")
        show(first, scores, args.k, reveal(args.site, first) if args.action == "reveal" else None)
