"""Offline replay. Run with --fetch once to populate the private cache."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

REV = "41b2755ada9e0b2d5c43bb0bdc03ecdea3dc88d5"
BASE = f"https://raw.githubusercontent.com/xcpcio/board-data/{REV}/data/icpc"
TRAIN = ["49th-nanjing", "50th-nanjing", "51st-nanjing"]
TEST = ["51st-shenyang", "51st-shanghai", "51st-nanchang"]
M = 60_000
F, END = 240*M, 300*M
AC, CE = "ACCEPTED", "COMPILATION_ERROR"
FIELDS = ["solved", "remaining", "attempts", "idle_min", "recent", "open_problems",
          "recent_open_runs", "easiest_left", "easiest_open"]


def source(name, kind, fetch=False):
    key = f"{name}-{kind}.json"
    digest = json.loads(Path("sources.json").read_text())[key]
    path = Path("raw") / key
    if fetch and not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urlopen(f"{BASE}/{name.replace('-', '/')}/{kind}.json", timeout=30) as r:
            data = r.read(2_000_001)
        if len(data) > 2_000_000 or sha256(data).hexdigest() != digest:
            raise ValueError(key)
        path.write_bytes(data)
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(key)
    return json.loads(data)


def load(name):
    c = source(name, "config")
    unit = 1000 if c["start_time"] < 10**11 else 1
    assert (c["end_time"] - c["start_time"]) * unit == END
    assert c["frozen_time"] * 1000 == END-F and c["penalty"] == 1200
    problems = {p["id"] for p in c["problems"]}
    assert len(problems) == len(c["problems"])
    events = []
    for r in source(name, "run"):
        t, p, s = r["timestamp"], r["problem_id"], r["status"]
        assert 0 <= t < END and p in problems
        assert s in {AC, CE, "WRONG_ANSWER", "RUNTIME_ERROR", "TIME_LIMIT_EXCEEDED", "NO_OUTPUT"}
        events.append((t, str(r["id"]), r["team_id"], p, s))
    assert len({r[1] for r in events}) == len(events)
    return c["start_time"] * unit, problems, events


def replay(events, stop):
    runs, solved, wrong = defaultdict(list), defaultdict(dict), Counter()
    penalty = Counter()
    for t, _, team, p, s in sorted(events):
        if t >= stop:
            break
        runs[team].append((t, p))
        if p in solved[team]:
            continue
        if s == AC:
            solved[team][p] = t
            penalty[team] += t//M + 20*wrong[team, p]
        elif s != CE:
            wrong[team, p] += 1
    return runs, solved, {u: (len(solved[u]), penalty[u]) for u in runs}


def batch(events, stop):
    # Independent reduction by problem, without replay state or sorted input.
    cells = defaultdict(list)
    for t, rid, u, p, s in events:
        if t < stop:
            cells[u, p].append((t, rid, s))
    board = {}
    for (u, _), attempts in cells.items():
        n, cost = board.setdefault(u, (0, 0))
        first = min((r for r in attempts if r[2] == "ACCEPTED"), default=None)
        if first:
            errors = sum(r < first and r[2] != "COMPILATION_ERROR" for r in attempts)
            board[u] = n+1, cost + (first[0]//1000 + errors*1200)//60
    return board


def snapshot(events, problems, stop):
    runs, solved, board = replay(events, stop)
    assert board == batch(events, stop)
    counts = Counter(p for row in solved.values() for p in row)
    features = {}
    for team, history in runs.items():
        left = problems.difference(solved[team])
        opened = left.intersection(p for _, p in history)
        recent = [p for t, p in history if t >= stop-30*M]

        def easiest(ps):
            return max((counts[p] for p in ps), default=0) / max(1, len(runs)-1)

        features[team] = [len(solved[team]), len(left), len(history),
                          (stop-history[-1][0])/M, len(recent), len(opened),
                          sum(p in left for p in recent), easiest(left), easiest(opened)]
    return features


def outcomes(events):
    runs, solved, board = replay(events, END)
    assert board == batch(events, END)
    new = {u: [t for t in row.values() if F <= t < END] for u, row in solved.items()}
    # 4 denotes administrative censoring at the end of interval 3.
    bucket = {u: (min(times, default=END)-F)//(15*M) for u, times in new.items()}
    return bucket, dict(active=len(runs), last_runs=sum(t >= F for t, *_ in events),
                        pairs=sum(map(len, new.values())), active_positive=sum(bool(v) for v in new.values()),
                        solves=sum(n for n, _ in board.values()), penalty=sum(p for _, p in board.values()))


if __name__ == "__main__":
    import sys
    for name in TRAIN + TEST:
        for kind in ("config", "run"):
            source(name, kind, "--fetch" in sys.argv)
        print(name, outcomes(load(name)[2])[1])
