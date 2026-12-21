# The agents, per milestone: the baseline

The milestones 75 to 85 as they stood on 2026-12-21, before the
documentation rework (milestone 86) cut the docs the agents read: the
baseline the rework is judged against (#4528). No gate reads it. Each
column's meaning is `devtools/agent_metrics.py`'s module doc; the
command, from a checkout whose `origin` is this repository:

```bash
python3 devtools/agent_metrics.py 75 76 77 78 79 80 81 82 83 84 85
```

| milestone | issues | closed | merged PRs | first pass | ungated | split-prelaunch | split-midrun | enumerated | run-failure | run-follow-up | needs-user | merged issues | follow-ups / merged issue |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 75 | 99 | 99 | 97 | 0/97 (0%) | 97 | 0 | 0 | 0 | 0 | 0 | 0 | 97 | 0.00 |
| 76 | 23 | 23 | 23 | 19/23 (83%) | 4 | 0 | 2 | 0 | 2 | 1 | 0 | 23 | 0.04 |
| 77 | 16 | 16 | 9 | 8/9 (89%) | 1 | 0 | 4 | 0 | 0 | 0 | 0 | 9 | 0.00 |
| 78 | 8 | 8 | 8 | 6/8 (75%) | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 0.00 |
| 79 | 21 | 20 | 21 | 20/21 (95%) | 1 | 0 | 4 | 0 | 0 | 2 | 0 | 20 | 0.10 |
| 80 | 11 | 11 | 11 | 3/11 (27%) | 8 | 0 | 0 | 0 | 0 | 1 | 0 | 11 | 0.09 |
| 81 | 19 | 3 | 5 | 5/5 (100%) | 0 | 5 | 0 | 0 | 0 | 6 | 0 | 2 | 3.00 |
| 82 | 10 | 10 | 10 | 3/10 (30%) | 7 | 0 | 2 | 0 | 0 | 0 | 0 | 10 | 0.00 |
| 83 | 6 | 6 | 6 | 2/6 (33%) | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0.00 |
| 84 | 22 | 18 | 22 | 12/22 (55%) | 9 | 1 | 2 | 0 | 0 | 0 | 4 | 17 | 0.00 |
| 85 | 13 | 1 | 1 | 1/1 (100%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0.00 |

Read with it: a merged PR with no `tier4` status is counted ungated and
no first pass; the status itself landed within milestone 75 (#3614), and
none of that milestone's merged PRs carries one, so its 0% is no gate's
verdict. The kind labels are counted as they stand: milestone 75 carries
none, and a `needs-user` park a run lifted is gone. Milestone 85
was open on the date.
