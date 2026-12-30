import unittest
from study import np, fit, TRAIN, TEST
from replay import AC, CE, F, END, M, replay, batch, snapshot, outcomes, load


class Checks(unittest.TestCase):
    def test_clics_local_only(self):
        import clics, json, subprocess, sys, tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            folder = Path(tmp)

            def save(name, data):
                (folder / (name+".json")).write_text(json.dumps(data))

            contest = dict(duration="5:00:00", scoreboard_freeze_duration="1:00:00",
                           scoreboard_type="pass-fail", penalty_time="0:20:00")
            save("contest", contest)
            save("problems", [{"id": str(i)} for i in range(13)])
            save("submissions", [dict(id=str(i), team_id=f"private-{i}", problem_id="0",
                                      contest_time=t) for i, t in enumerate(
                ["3:59:59.998", "3:00:00", "3:01:00", "4:00:00", "3:05:00", "3:06:00"])])
            decisions = [dict(submission_id=str(i), judgement_type_id="AC", end_contest_time=t)
                         for i, t in enumerate(["3:59:59.999","4:00:00","4:00:00.001",
                                                "4:01:00", None, "3:06:00.4"])]
            save("judgements", decisions)
            config, runs, omitted = clics.read(folder)
            self.assertEqual((len(runs), omitted, runs[0]["timestamp"]), (2, 3, F-2))
            cmd = [sys.executable, "watch.py", "clics", tmp]
            result = subprocess.check_output(cmd, text=True)
            self.assertIn("3 omitted", result)
            self.assertNotIn("private-", result)
            for i in (1, 2, 3, 4):
                decisions[i]["judgement_type_id"] = "WA"
            save("judgements", decisions)
            save("contest", dict(contest, penalty_time=20))
            self.assertEqual(result, subprocess.check_output(cmd, text=True))
            save("judgements", decisions + [decisions[0]])
            with self.assertRaisesRegex(ValueError, "rejudgement"):
                clics.read(folder)
            for i in (1, 2):
                decisions[i].update(current=False, simplified_judgement_type_id="AC")
            for code, status in (("AC", AC), ("RE", "REJECTED"), ("CE", CE)):
                decisions[5].pop("judgement_type_id", None)
                decisions[5]["simplified_judgement_type_id"] = code
                save("judgements", decisions)
                _, resolved, omitted = clics.read(folder)
                self.assertEqual((resolved[-1]["status"], omitted), (status, 3))
            for code, result in (("WA", "WRONG_ANSWER"), ("TLE", "TIME_LIMIT_EXCEEDED")):
                decisions[5].update(judgement_type_id=code, simplified_judgement_type_id="RE")
                save("judgements", decisions)
                self.assertEqual(clics.read(folder)[1][-1]["status"], result)
            for code in ("AC", "CE"):
                decisions[5].update(judgement_type_id=code, simplified_judgement_type_id="RE")
                save("judgements", decisions)
                with self.assertRaisesRegex(ValueError, "Conflicting"):
                    clics.read(folder)
            decisions[5].update(judgement_type_id="RTE", simplified_judgement_type_id="RE")
            save("judgements", decisions)
            self.assertEqual(clics.read(folder)[1][-1]["status"], "RUNTIME_ERROR")
            decisions[5]["simplified_judgement_type_id"] = "AC"
            save("judgements", decisions)
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                clics.read(folder)
            decisions[5].update(current=False, judgement_type_id="AC")
            save("judgements", decisions)
            with self.assertRaisesRegex(ValueError, "rejudgement"):
                clics.read(folder)
            save("contest", dict(contest, duration="4:59:59"))
            with self.assertRaisesRegex(ValueError, "configuration"):
                clics.read(folder)

    def test_export_matches_original_fit(self):
        import watch
        from peer_check import sample
        from unittest.mock import patch
        x, y = map(np.concatenate, zip(*(sample(n) for n in TRAIN)))
        predict, _, _ = fit(x, np.where(y, 0, 4))
        for site, name in watch.SITES.items():
            first, scores = watch.archived(site)
            _, problems, runs = load(name)
            features = snapshot(runs, problems, F)
            original = predict(np.array([features[u] for u in first]))[:, 2]
            np.testing.assert_allclose(scores["model"], original, atol=1e-14, rtol=0)
            for k in (5, 10, 20):
                np.testing.assert_array_equal(watch.picks(scores, k),
                                              np.argsort(-original, kind="stable")[:k])
        with patch("pathlib.Path.read_bytes", return_value=b"changed"):
            with self.assertRaises(RuntimeError):
                watch.select(*watch.demo())

    def test_watch_prefix_only(self):
        from replay import source
        import watch
        for site in TEST:
            config, runs = source(site, "config"), source(site, "run")
            before = [r for r in runs if r["timestamp"] < F]
            # Even a suffix with no usable verdict or team keys must be ignored.
            changed = [{"timestamp": F}, {"timestamp": END-1}] + before
            renamed = [dict(r, team_id="alias-" + r["team_id"]) for r in before]
            first, scores = watch.select(config, runs)
            self.assertEqual(set(first), {r["team_id"] for r in before})
            for variant in (before, changed, renamed):
                local, other = watch.select(config, variant)
                self.assertEqual(list(first.values()), list(local.values()))
                for rule in watch.RULES:
                    np.testing.assert_array_equal(scores[rule], other[rule])
                np.testing.assert_array_equal(watch.picks(scores, 10), watch.picks(other, 10))

    def test_watch_ties_and_totals(self):
        import watch
        s = np.array([3, 2, 2, 2, 2, 1])
        y = np.array([1, 0, 1, 1, 1, 0])
        self.assertEqual(watch.expected(s, y, 3), 2.5)
        np.testing.assert_array_equal(watch.picks({"model": s}, 3), [0, 1, 2])
        rows = watch.report()
        self.assertEqual(len(rows), 48)
        for row in rows:
            self.assertAlmostEqual(row["hits"]+row["wasted"], row["slots"])
            self.assertAlmostEqual(row["coverage"], row["hits"]/row["positives"])
            if row["site"] != "pooled" and row["rule"] == "random":
                self.assertAlmostEqual(row["coverage"], row["capacity"]/row["eligible"])
        pooled = [r["hits"] for r in rows if r["site"] == "pooled" and r["capacity"] == 10]
        np.testing.assert_allclose(pooled, [20, 13, 18+1/14, 9.9342948718])

    def test_boundaries(self):
        events = [(F-1, "1", "a", "x", AC), (F, "2", "a", "x", AC),
                  (F, "3", "b", "x", AC), (F+15*M, "4", "a", "y", AC),
                  (END-1, "5", "c", "x", AC), (END, "6", "d", "x", AC)]
        self.assertEqual(outcomes(events)[0], {"a": 1, "b": 0, "c": 3})
        self.assertEqual(set(snapshot(events, {"x", "y"}, F)), {"a"})

    def test_gap_and_repeat(self):
        e = [(F-6*M, "a", "u", "p", CE), (F-5*M, "b", "u", "p", AC),
             (F+1, "c", "u", "p", AC)]
        self.assertEqual(snapshot(e, {"p"}, F-5*M)["u"][0], 0)
        self.assertEqual(outcomes(e)[0]["u"], 4)

    def test_penalty(self):
        e = [(i*M+999, str(i), "a", "x", s) for i, s in
             enumerate([CE, "WRONG_ANSWER", AC, "WRONG_ANSWER", AC])]
        for board in (batch(e, END), replay(e[::-1], END)[2]):
            self.assertEqual(board, {"a": (1, 22)})

    def test_archive(self):
        for name, expected in zip(TRAIN+TEST, [160, 165, 170, None, None, None]):
            _, ps, events = load(name)
            _, audit = outcomes(events)
            if expected:
                self.assertEqual(audit["pairs"], expected)
            for cutoff in (F, F-5*M):
                prefix = [e for e in events if e[0] < cutoff]
                edited = [e if e[0] < cutoff else (*e[:4], CE) for e in events]
                x = snapshot(events, ps, cutoff)
                self.assertEqual(x, snapshot(prefix[::-1], ps, cutoff))
                self.assertEqual(x, snapshot(edited, ps, cutoff))
                suffix = [e for e in events if e[0] >= cutoff]
                self.assertEqual(x, snapshot(prefix + suffix[::-1], ps, cutoff))

    def test_forecast(self):
        x = np.arange(12).reshape(6, 2)
        predict, _, count = fit(x, np.array([4, 1, 0, 4, 3, 2]))
        self.assertEqual(count, 18)
        p = predict(x)
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        np.testing.assert_allclose(p[:1], predict(x[:1]))

    def test_pinned_files(self):
        import json
        from unittest.mock import patch
        from pathlib import Path
        from replay import source, REV
        self.assertEqual(REV, "41b2755ada9e0b2d5c43bb0bdc03ecdea3dc88d5")
        self.assertEqual(set(json.loads(Path("sources.json").read_text())),
                         {f"{n}-{kind}.json" for n in TRAIN+TEST for kind in ("run", "config")})
        with patch.object(Path, "read_bytes", return_value=b"changed"):
            with self.assertRaises(ValueError):
                source(TRAIN[0], "run")


    def test_exploratory_comparison(self):
        from peer_check import GROUPS, compare
        from replay import FIELDS
        self.assertEqual([[FIELDS.index(f) for f in fields] for fields in GROUPS],
                         [[0], [0,2,3,4,5,6], [0,7,8], [0,2,3,4,5,6,7,8]])
        scores = compare()
        np.testing.assert_allclose(scores[-1], scores[:3].mean(axis=0))
        np.testing.assert_allclose(scores, [
            [.223212, .200862, .201705, .196081, .196099],
            [.227527, .213363, .226654, .213858, .213850],
            [.219408, .200678, .215122, .202980, .202984],
            [.223382, .204967, .214494, .204306, .204311]], atol=1e-6, rtol=0)
