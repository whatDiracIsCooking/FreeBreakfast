"""devtools/agent_metrics.py: each column's arithmetic over a canned record
of two milestones, and the gathering over a stub `gh` (#4528). Nothing
here reaches GitHub."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


agent_metrics = _load("devtools_agent_metrics", _ROOT / "devtools" / "agent_metrics.py")


def _status(state: str, at: str) -> dict:
    return {"context": "tier4", "state": state, "created_at": at}


# Two milestones as `gather` records them.
CANNED = [
    {
        "number": 1,
        "title": "one",
        "issues": [
            {"number": 10, "state": "closed", "labels": ["wave-0"]},
            {"number": 11, "state": "closed", "labels": ["split-midrun"]},
            {"number": 12, "state": "closed", "labels": ["run-follow-up"]},
            {"number": 13, "state": "open", "labels": ["needs-user", "run-failure"]},
            {"number": 14, "state": "closed", "labels": ["split-prelaunch"]},
        ],
        "pulls": [
            # First status a success: a first pass.
            {"number": 20, "issues": [10], "statuses": [_status("success", "T1")]},
            # A failure first, a success after: not a first pass, whatever
            # order the list comes in.
            {
                "number": 21,
                "issues": [11],
                "statuses": [_status("success", "T3"), _status("failure", "T2")],
            },
            # No tier4 at all: ungated, not a first pass.
            {"number": 22, "issues": [12], "statuses": []},
            # A second PR on an issue already merged counts as a PR only.
            {"number": 23, "issues": [10], "statuses": [_status("success", "T4")]},
        ],
    },
    {
        "number": 2,
        "title": "two",
        "issues": [
            {"number": 30, "state": "closed", "labels": ["enumerated"]},
            {"number": 31, "state": "open", "labels": []},
        ],
        "pulls": [],
    },
]


def test_columns_over_two_milestones():
    one, two = (agent_metrics.row(r) for r in CANNED)
    assert one == {
        "milestone": 1,
        "issues": 5,
        "closed": 4,
        "merged PRs": 4,
        "first pass": 2,
        "ungated": 1,
        "split-prelaunch": 1,
        "split-midrun": 1,
        "enumerated": 0,
        "run-failure": 1,
        "run-follow-up": 1,
        "needs-user": 1,
        "merged issues": 3,
        "follow-ups / merged issue": 1 / 3,
    }
    assert two == {
        "milestone": 2,
        "issues": 2,
        "closed": 1,
        "merged PRs": 0,
        "first pass": 0,
        "ungated": 0,
        "split-prelaunch": 0,
        "split-midrun": 0,
        "enumerated": 1,
        "run-failure": 0,
        "run-follow-up": 0,
        "needs-user": 0,
        "merged issues": 0,
        "follow-ups / merged issue": None,
    }
    lines = agent_metrics.table([one, two]).splitlines()
    assert (
        lines[2]
        == "| 1 | 5 | 4 | 4 | 2/4 (50%) | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 3 | 0.33 |"
    )
    assert lines[3] == "| 2 | 2 | 1 | 0 | 0/0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | - |"


def test_linked_reads_closing_keywords_and_part_of():
    body = "Closes #1, fixes #2\nPart of #3\nResolved: #4\nsee #5\nclosed#6"
    assert agent_metrics.linked(body) == {1, 2, 3, 4}
    assert agent_metrics.linked(None) == set()


def _stub(routes: dict[str, object]):
    calls = []

    def gh(path: str):
        calls.append(path)
        base = path.split("per_page=")[0].rstrip("?&")
        if "page=" in path and not path.endswith("page=1"):
            return []
        return routes[base]

    return gh, calls


def test_gather_links_prs_and_reads_every_head():
    R = agent_metrics.REPO
    routes = {
        f"{R}/milestones/7": {"number": 7, "title": "t", "created_at": "2026-01-02"},
        f"{R}/issues?milestone=7&state=all": [
            {"number": 1, "state": "closed", "labels": [{"name": "run-failure"}]},
            # A PR in the milestone's listing is no issue.
            {"number": 9, "state": "closed", "labels": [], "pull_request": {}},
        ],
        f"{R}/pulls?state=closed&sort=created&direction=desc": [
            {
                "number": 5,
                "created_at": "2026-01-05",
                "merged_at": "x",
                "body": "Closes #1",
            },
            # Unmerged: skipped.
            {
                "number": 4,
                "created_at": "2026-01-04",
                "merged_at": None,
                "body": "Closes #1",
            },
            # Names no issue of the milestone.
            {
                "number": 3,
                "created_at": "2026-01-03",
                "merged_at": "x",
                "body": "Closes #2",
            },
            # Older than the milestone: the listing stops.
            {
                "number": 2,
                "created_at": "2026-01-01",
                "merged_at": "x",
                "body": "Closes #1",
            },
        ],
        f"{R}/pulls/5/commits": [{"sha": "a"}],
        f"{R}/issues/5/events": [
            {"event": "head_ref_force_pushed", "commit_id": "b"},
            {"event": "merged", "commit_id": "m"},
        ],
        f"{R}/commits/a/statuses": [
            _status("success", "T2"),
            {"context": "lint", "state": "success", "created_at": "T0"},
        ],
        f"{R}/commits/b/statuses": [_status("failure", "T1")],
    }
    gh, calls = _stub(routes)
    (record,) = agent_metrics.gather(gh, [7])
    assert record["issues"] == [
        {"number": 1, "state": "closed", "labels": ["run-failure"]}
    ]
    assert record["pulls"] == [
        {
            "number": 5,
            "issues": [1],
            "statuses": [_status("failure", "T1"), _status("success", "T2")],
        }
    ]
    assert not any("/pulls/2/" in c or "/pulls/3/" in c for c in calls)
    r = agent_metrics.row(record)
    assert (r["first pass"], r["ungated"], r["run-failure"]) == (0, 0, 1)


def test_cannot_run_exits_2(capsys):
    def gh(path: str):
        raise agent_metrics.MetricsError("gh is not installed")

    assert agent_metrics.main(["1"], gh=gh) == 2
    assert "cannot run" in capsys.readouterr().err
