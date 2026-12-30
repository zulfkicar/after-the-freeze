"""Narrow local pass-fail export reader. No API calls or roster data."""
import json
import re
from replay import AC, CE, END, F, M

VERDICTS = {"AC": AC, "CE": CE, "WA": "WRONG_ANSWER", "TLE": "TIME_LIMIT_EXCEEDED",
            "RTE": "RUNTIME_ERROR", "RE": "REJECTED", "NO": "NO_OUTPUT"}


def millis(value):
    match = re.fullmatch(r"([0-9]+):([0-5][0-9]):([0-5][0-9])(?:\.([0-9]{1,3}))?", value)
    if not match:
        raise ValueError("Expected unsigned H:MM:SS with optional milliseconds.")
    h, m, s, ms = match.groups("0")
    return ((int(h)*60+int(m))*60+int(s))*1000 + int(ms.ljust(3, "0"))


def read(folder):
    def local(name):
        return json.loads((folder / (name + ".json")).read_bytes())

    c, problems = local("contest"), local("problems")
    penalty = c["penalty_time"]
    if (millis(c["duration"]) != END or millis(c["scoreboard_freeze_duration"]) != END-F
            or c["scoreboard_type"] != "pass-fail"
            or (penalty != 20 and millis(penalty) != 20*M)
            or len(problems) != 13 or len({p["id"] for p in problems}) != 13):
        raise ValueError("Unsupported contest configuration.")
    config = dict(start_time=0, end_time=18000, frozen_time=3600, penalty=1200,
                  problems=[{"id": p["id"]} for p in problems])
    before = {}
    for sub in local("submissions"):
        t = millis(sub["contest_time"])
        if t >= F:
            continue
        key = sub["id"]
        if key in before:
            raise ValueError("Duplicate submission.")
        before[key] = dict(id=key, timestamp=t, team_id=sub["team_id"], problem_id=sub["problem_id"])
    for j in local("judgements"):
        run = before.get(j["submission_id"])
        if run is None or j.get("end_contest_time") is None:
            continue
        end = millis(j["end_contest_time"])
        if end >= F:
            continue
        detail = j.get("judgement_type_id")
        simple = j.get("simplified_judgement_type_id")
        if detail is None and simple is None:
            continue
        if end < run["timestamp"] or "status" in run or j.get("current") is False:
            raise ValueError("Invalid timestamp or ambiguous completed rejudgement.")
        # The CLICS example maps WA and TLE to generic rejection, not runtime error.
        if detail in VERDICTS and simple is not None and simple != detail:
            if simple != "RE" or detail in {"AC", "CE"}:
                raise ValueError("Conflicting detailed and simplified verdicts.")
        code = detail if detail in VERDICTS else simple
        if code not in VERDICTS:
            raise ValueError("Unsupported judgement.")
        run["status"] = VERDICTS[code]
    resolved = [r for r in before.values() if "status" in r]
    return config, resolved, len(before)-len(resolved)
