# After the Freeze: Predicting Final-Hour Solves in ICPC Contests

In the last hour of an ICPC programming contest, teams keep submitting solutions but the public scoreboard stops updating. Two teams can enter the freeze with five problems solved. One has been trying several more problems, while the other has been quiet for two hours. Which team is more likely to solve again?

I used six regional contests to test whether submission history helps answer that question. I trained on three contests in Nanjing and tested on **1,223 team appearances** in Shenyang, Shanghai and Nanchang. Of those, **405** added a solve in the final hour.

The model using submission history and peer solve rates beat a model using only the number of problems solved in all three contests. Its average probability error (Brier score, lower is better) fell from **0.22338 to 0.20431**. It still expected about 30 more teams to solve in Shanghai than actually did.

This is a replay. The archive gives each submission’s time and eventual verdict, but not when the judge returned that verdict.

[Read the executed notebook](AfterTheFreeze.ipynb) · [Frozen evaluation plan](PLAN.md) · [Per-contest scores](results/scores.csv)

## A commentator has ten screens

Imagine covering the final hour with ten screens, one per team. A pick counts as a hit if that team solves another problem. Picking the ten highest probabilities in each contest gave **20 hits in 30 picks**. Following the most active teams would have given about 18. The difference came from one contest, Shanghai.

Try a round with 16 fictional teams. You only need Python, NumPy and the [saved model](logistic.json) alongside `watch.py` and `replay.py`.

```sh
python watch.py demo
```

For a real replay with [inputs cached](#reproduce-locally), run these commands separately. The first prints ten anonymous picks. The second reveals whether each pick paid off.

```sh
python watch.py pick shanghai
python watch.py reveal shanghai
```

In Shanghai, T076 had six solves and four recent attempts on still-open problems. It added a solve. T052 had nine solves and a 74.3% forecast, but added none. **Six screens caught a solve and four did not.** To match T076 locally, keep runs before 14,400,000 elapsed milliseconds and sort by timestamp, preserving file order for ties. Its first submission is row 78 counting from one. The label means the 76th distinct team to appear in that ordered prefix. No identity map is exported.

This [post-result exercise](WATCHLIST.md) uses the same three sites. We picked once per site using the original logistic forecast. The two human rules follow the highest solve counts or the most submissions in [03:30, 04:00) on problems still unsolved at 04:00. Random draws ten distinct teams uniformly. The table averages over all ways to fill the last slots from tied teams. The displayed list instead gives priority to earlier first appearances.

| Replay | Model hits | Wasted screens | Coverage of teams adding a solve | Solved hits | Recent hits | Random hits |
|---|---:|---:|---:|---:|---:|---:|
| Shenyang | 8 | 2 | 8/137 (5.84%) | 3.50 | **8.50** | 3.29 |
| Shanghai | 6 | 4 | 6/129 (4.65%) | 4.00 | 3.57 | 3.31 |
| Nanchang | 6 | 4 | 6/139 (4.32%) | 5.50 | 6.00 | 3.33 |
| Pooled | 20 | 10 | 20/405 (4.94%) | 13.00 | 18.07 | 9.93 |

Recent attempts beat the model in Shenyang and tied it in Nanchang. The model's pooled advantage over that rule came from Shanghai. At five screens per site the model caught 10 of 15 versus 7.50 expected for recent attempts. At twenty it caught 36 of 60 versus 34.68. Even a productive ten-screen list missed 385 of 405 positive teams. It cannot summarize the whole contest.

Use `python watch.py report` for [all rules, capacities, wasted slots and coverage](results/watchlist.csv).

<details>
<summary>Try your own contest (XCPCIO or CLICS)</summary>

For an offline replay of your own, run `python watch.py prefix my-replay` with local XCPCIO `config.json` and `run.json` in that folder. Use the same 13-problem, five-hour format, elapsed milliseconds, unique run IDs, anonymous team keys and resolved verdicts. Supply the complete pre-freeze field so peer fractions make sense. Later records are discarded by timestamp before reading their verdicts. Custom input supports picks only. These historical forecasts assume eventual verdicts, so they cannot guarantee what was knowable live.

**Local [CLICS subset](https://ccs-specs.icpc.io/2026-01/contest_api).** Run `python watch.py clics my-export` with [clics.py](clics.py), a `contest.json` object and three arrays in `problems.json`, `submissions.json` and `judgements.json`. Use 13 problems, five hours, a one-hour freeze, `scoreboard_type` of `pass-fail` and `penalty_time` of 20 or `0:20:00`. Times are unsigned H:MM:SS with optional milliseconds.

Both submission and judgement completion must precede 04:00. Either `judgement_type_id` or `simplified_judgement_type_id` suffices (AC, WA, CE, TLE, RTE, RE or NO). RE means rejected and can summarize WA, TLE, RTE or NO. Conflicting known codes, multiple completions or a completed `current: false` judgement before cutoff stop the replay. Pending decisions are counted and omitted. Match first-run rows within the resolved subset. Overwritten verdicts cannot be recovered. Tested on synthetic records only.

</details>

## Two teams at minute 240

![Anonymous Shanghai teams with five solves receive 72.7% and 38.6% forecasts](results/pair.png)

Team A made 14 submissions, including five in the last half hour on problems still unsolved at the freeze. Team B made ten submissions and had been quiet for over two hours. A had tried two problems it had yet to solve. B had tried none of its remaining eight. The highest peer solve rate among remaining problems was 3.9% for both.

The richer model put A well ahead. Neither solved again. Repeated submissions can signal progress or a team stuck on the same bug. Silence leaves work away from the judge invisible.

This is an illustration chosen after evaluation. To reproduce it, [pair](figures.py) takes Shanghai teams with five solves and selects the largest recent open-run count and the longest idle time, breaking ties by replay order. Only pre-freeze information selects the rows. For a miss in the other direction, a Nanchang team with two solves and no attempted problem left open got **13.2%** and solved again in minutes [285, 300). The notebook extracts the largest absolute error in each city.

## What transferred

Each contest gets one vote in the mean. Within a contest, Brier is the average of (forecast − outcome)² over eligible teams, with outcome 1 for any new solve and 0 otherwise. Lower is better. The pooled test count was **405 of 1,223** team appearances.

| Test event | Positive / eligible | Constant | Solved | Logistic | Hazard |
|---|---:|---:|---:|---:|---:|
| Shenyang | 137 / 416 | .22348 | .22321 | .19610 | .19604 |
| Shanghai | 129 / 390 | .22382 | .22753 | .21385 | .21349 |
| Nanchang | 139 / 417 | .22444 | .21941 | .20298 | .20408 |
| Equal contest mean | | .22391 | .22338 | **.20431** | .20454 |
| Mean with five-minute gap | | .22391 | .22337 | **.20777** | .20797 |

The primary difference was −0.01907. With the snapshot moved to minute 235 and models refitted on earlier snapshots, it was −0.01560. Every team was already active at 235. The gap removes information but leaves the label window unchanged. It cannot guarantee all earlier verdicts had returned.

**Do peer solve rates help beyond activity?** An [exploratory check](peer_check.py) on these same sites dropped the redundant remaining count. Adding both peer fractions to solved count and activity lowered equal-contest Brier from 0.204967 to 0.204306. Only Shenyang improved. Shanghai and Nanchang got slightly worse. The [notebook](AfterTheFreeze.ipynb) includes the site table, also available via `python peer_check.py`. The original evaluation stands.

The hazard model edged ahead in two cities and lost by more in Nanchang. Its mean was just 0.00023 worse. Both richer models use exactly the same snapshot. The hazard model adds a clock but receives no new evidence as the hour unfolds. Their probabilities differed by only 1.2–1.5 percentage points on average within each city. There is little evidence here that modelling the timing helps the hour-level decision.

![Observed versus forecast solve fractions with counts for three held-out contests](results/calibration.png)

Shanghai's mean forecast was **40.7%**, versus **33.1%** observed. The pooled training rate was 38.0%. Shanghai's features pushed the average forecast above that rate while the observed rate fell below it. In the largest bin, 204 teams averaged 32.1% and only 48 solved (23.5%). Every occupied bin ran high. In Shenyang the 20–40% bin was also optimistic (28.9% versus 17.5%). In Nanchang the overall mean was close (33.0% versus 33.3%), concealing errors in opposite directions.

Different problem sets or team mixes could change the relationship between early submissions and later success. The data cannot isolate the cause. [Calibration counts](results/calibration.csv) cover all models and both cutoffs in five equal-width bins, left inclusive with 1 included in the last. Small bins deserve little weight.

## From archived runs to examples

The [XCPCIO board-data archive](https://github.com/xcpcio/board-data/tree/41b2755ada9e0b2d5c43bb0bdc03ecdea3dc88d5/data/icpc) supplies config.json and run.json under each edition/city. [SHA-256 checksums](sources.json) pin all twelve files (4,435,587 bytes). No team profiles, names or judge access are needed. Team and problem keys only group events. Run IDs order timestamp ties. No identifiers enter the models.

| Edition and city | UTC date | Split | Runs | Final-hour new pairs | Teams adding a solve / eligible |
|---|---|---|---:|---:|---:|
| 49th Nanjing | 2024-11-03 | Train | 4,328 | 160 | 143 / 359 |
| 50th Nanjing | 2025-11-09 | Train | 4,075 | 165 | 131 / 359 |
| 51st Nanjing | 2026-11-08 | Train | 5,115 | 170 | 141 / 373 |
| 51st Shenyang | 2026-11-15 | Test | 4,902 | 153 | 137 / 416 |
| 51st Shanghai | 2026-12-06 | Test | 5,068 | 151 | 129 / 390 |
| 51st Nanchang | 2026-12-20 | Test | 5,556 | 155 | 139 / 417 |

Nanjing aggregates were known during feasibility work. The three later sites were reserved together before inspecting their runs. Training pooled 415 positives in 1,091 appearances. No tuning or refitting between sites. Teams may recur across events. Three later contests in one edition give limited evidence about other years or regions.

1. **Clock.** [Replay](replay.py) normalizes epoch seconds in the 49th configuration and milliseconds elsewhere. Freeze length is in seconds. Elapsed run times are milliseconds. Check bounds, verdicts, problem keys and unique run IDs before sorting.
2. **Roster.** Include any team with a submission in [0, cutoff), across all recorded divisions. Teams with no observed submissions cannot enter. The replay never conditions eligibility on later activity.
3. **Target.** Count a problem once at its earliest ACCEPTED submission. A first acceptance in [240, 300) minutes counts even at exactly 240. A repeated acceptance does not. At the earlier cutoff, a first solve in [235, 240) is hidden from predictors and earns no target credit.
4. **Score check.** An independent batch scorer groups runs by team and problem and finds minimum accepted times. Both scorers charge whole elapsed minutes plus 20 per previous failure on solved problems, excluding compilation errors and counting NO_OUTPUT as a failure. Later attempts add no penalty. Solved counts and penalties matched team by team at both cutoffs and at the finish. [Audit totals](results/audit.csv) include final penalty minutes. Both methods assume the same rules. Official standings and eligibility remain unverified, so there are no rank claims.
5. **Timing limit.** This is retrospective submission-time replay. Only eventual verdicts are available. An earlier run could still have been pending at the freeze.

## Models

[Training code](study.py) fits a constant pooled prevalence, logistic regression on solved count, logistic regression on all nine features and a discrete-time first-solve model. Numeric snapshot features use training means and standard deviations. Logistic fits use L2 regularization with C=1.

The full snapshot includes solved and remaining problems, submission count, minutes since last submission, submissions in the last 30 minutes, number of attempted but unsolved problems, recent runs on those problems and two maximum peer solve fractions. The maxima cover all remaining problems and attempted remaining problems respectively, with zero for an empty set. Peer fractions use other eligible teams at the same cutoff. All six sets have 13 problems. Remaining equals 13 minus solved, so it duplicates information and changes the effective L2 penalty on that direction. The frozen comparison retains both. The improvement cannot be assigned to any one feature.

The hazard fit expands training into 3,645 at-risk rows. Four 15-minute slots have indicator columns and shared snapshot slopes. A team exits after its first new solve or the fourth slot. The final probability is one minus the product of the four conditional probabilities of staying unsolved for another interval.

## Reproduce locally

Use Python 3.13 in a fresh virtual environment from this directory. The first fetch verifies every file and skips cached downloads. Subsequent steps work offline. Run with assertions enabled.

```sh
python -m pip install -r requirements.txt
python replay.py --fetch
python -m unittest -v
python figures.py
python watch.py report
python execute.py
```

For forecast tables alone, run `python study.py`. [export_model.py](export_model.py) reproduces the fixed coefficients from Nanjing. The [tests](test_study.py) check exported probabilities and picks against the fitted model, cutoff boundaries, penalties, integrity and future-event changes. Raw files and local environments are ignored. The notebook embeds both plots for reading without data access.
