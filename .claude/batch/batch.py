#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["anthropic>=1.0"]
# ///
"""Submit a Claude Message Batch, poll it, and collect the results.

The Batches API runs Messages API requests asynchronously at 50% of standard
token prices: up to 100,000 requests per batch, most finishing inside an hour
(24h ceiling), results retrievable for 29 days.

This is a standalone PEP 723 script. `uv run --script` builds it an isolated
environment, so the repo's `pyproject.toml` and `uv.lock` stay untouched -- it
is deliberately not part of the project's Python tooling layer.

    export ANTHROPIC_API_KEY=sk-ant-...     # or `ant auth login`

    uv run --script .claude/batch/batch.py run prompts.jsonl --label mine

    # or drive the phases separately
    uv run --script .claude/batch/batch.py submit prompts.jsonl --dry-run
    uv run --script .claude/batch/batch.py submit prompts.jsonl --label mine
    uv run --script .claude/batch/batch.py status --label mine
    uv run --script .claude/batch/batch.py results --label mine --wait
    uv run --script .claude/batch/batch.py retry --label mine  # the failures
    uv run --script .claude/batch/batch.py merge --label mine  # one file

`--max-spend` (default $10) refuses any submission whose *worst case* exceeds
it, so a run that clears the check cannot overspend. The worst case assumes
every request emits its full max_tokens and writes the shared cache block
rather than reading it, which is pessimistic by design: the cheap fix is a
realistic `--max-tokens`, not a bigger ceiling. A model with no price on file
here is refused too, since its worst case cannot be bounded; `--max-spend 0`
lifts the ceiling for both.

`--json-schema FILE` constrains every reply to a JSON Schema, so the `text`
field of each result is parseable rather than prose you have to re-read; a
reply that still does not parse (cut off at max_tokens, say) is counted and
marked `json_error` when the results are collected.
`.claude/batch/audit.json` is one such schema, shaped to the `audit`
skill's findings contract:

    uv run --script .claude/batch/batch.py run \
        --files 'docs/**/*.md' --template audit-prompt.md \
        --system CLAUDE.md --json-schema .claude/batch/audit.json

Input
-----
A `.jsonl` file of one object per line, each either

    {"custom_id": "q1", "prompt": "..."}
    {"custom_id": "q2", "messages": [{"role": "user", "content": "..."}]}

with optional per-request `system`, `model`, `max_tokens`, `effort` and
`json_schema` keys overriding the command line. A `.json` file may instead
hold one JSON array of such objects. Any other file is read as plain text,
one prompt per line, custom_ids assigned as `req-000000`. A custom_id is 1 to
64 letters, digits, `_` or `-`, the API's own rule.

`--files GLOB...` makes one request per matching file instead, its prompt
`--template FILE` with `{path}` and `{content}` filled in (a bare header and
the file by default). Its custom_id is the path with every other character
turned into `_` (and a hash suffix when it would pass 64).

`--system FILE` puts a shared system prompt in front of every request as a
*cached* block, so one large common context is written to cache once and read
at a fraction of the input rate on every request after -- stacking with the
50% batch discount.

An input over the per-batch caps (100,000 requests, 256 MB) is refused unless
`--split` is given, which submits it as several batches recorded as one
submission: `status`, `results`, `retry`, `cancel` and `merge` then act on
every part.

Choosing a batch
----------------
Every command after `submit` takes a batch id, or `--label NAME` for the
newest submission given that label, or nothing for the newest submission
recorded in this checkout. Several sessions submitting from one checkout
share that record, so label your submissions: "the last one" may be another
session's.

`retry` resubmits the failures worth another attempt -- not those the API
rejected as malformed or unauthorised, nor (without `--include-canceled`) the
ones you canceled -- with the settings the original submission was made with
(`--system`, `--json-schema`, `--model`, ...), each overridable on its
command line. `--truncated` adds the replies that ran out of max_tokens; give
it a larger `--max-tokens`.

Credentials
-----------
The SDK resolves the key from ANTHROPIC_API_KEY or an `ant auth login`
profile. When ANTHROPIC_API_KEY is unset, this script hands it
ANTHROPIC_API_KEY_FREE_BREAKFAST instead: that is the name the devcontainer
carries it under (`HOST_ENV_PASSTHROUGH` in devtools/config.sh), because an
ANTHROPIC_API_KEY in the environment Claude Code starts in would be taken up
by Claude Code itself. The key is never logged or stored -- `batch-state.json`
holds only batch ids, labels and the submission's settings -- and every line
printed is passed through a redactor as a backstop, so an `sk-ant-...` string
arriving from somewhere we do not control (an error body, a prompt file) is
masked rather than echoed.

Output
------
JSONL, one object per request: custom_id, status, text, stop_reason, usage,
written to `results/<batch id>.jsonl` beside this script unless `-o` names
another file (`-o -` for stdout). The file is written under a temporary name
and renamed into place once complete, so a file of that name is never a
partial one. `merge` follows a submission through its retries and writes
`results/<first batch id>.merged.jsonl`, one record per custom_id, the best
attempt winning.

That directory and `batch-state.json` live beside the script and are
gitignored, so run it from the main checkout: a copy in a worktree keeps its
state and results there, and they go with it. The results stay downloadable
from the API for 29 days either way. The API returns results in arbitrary
order, so they are keyed by custom_id and never by position. The closing
summary reports real spend from the returned usage, not the pre-flight
estimate.
"""

import argparse
import contextlib
import fcntl
import glob
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

# (input, output) USD per million tokens, first-party rates. Batches pay half.
# From the claude-api skill's model table (cached 2026-11-03); the pricing
# page is the authority, so refresh this when a model is added.
PRICES = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-mythos-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-mythos-5-1": (10.0, 50.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-mythos-5": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.0, 5.0),
}
# A model whose rates step up past a prompt size: (threshold, rates beyond).
# The prompt is every input token, cached or not.
LONG_PROMPT = {
    "claude-haiku-5-5": (100_000, (0.50, 2.50)),
}
DEFAULT_MODEL = "claude-opus-5-5"
BATCH_DISCOUNT = 0.5

# A cache read is a multiple of the model's input rate, and the multiple is
# per-model -- it is not a flat 0.1x on the newest models.
CACHE_READ = {
    "claude-fable-5-2": 0.025,
    "claude-mythos-5-2": 0.025,
    "claude-fable-5-1": 0.025,
    "claude-mythos-5-1": 0.025,
    "claude-opus-5-5": 0.05,
    "claude-sonnet-5-5": 0.05,
}
CACHE_READ_DEFAULT = 0.1
# A write costs more for the longer TTL, which is why the TTL is a flag and
# the two are billed apart.
CACHE_WRITE = {"5m": 1.25, "1h": 2.0}
MAX_REQUESTS = 100_000
# The documented cap is 256 MB; stop a little short of it so a batch is never
# rejected over our own framing overhead.
MAX_BYTES = 250_000_000
CUSTOM_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# A reply's thinking counts against its max_tokens, so a small cap can be
# spent before any text is written. Below this, warn before submitting.
THIN_MAX_TOKENS = 4000

# Polling rides out transient API errors with a backoff, up to this many in a
# row; the batch itself is unaffected by any of them.
POLL_MAX_FAILURES = 20
POLL_MAX_DELAY = 600

STATE = Path(__file__).with_name("batch-state.json")
STATE_LOCK = Path(__file__).with_name("batch-state.lock")
RESULTS = Path(__file__).with_name("results")

DEFAULT_TEMPLATE = "File: {path}\n\n{content}"

# The flags a submission is made with, recorded so `retry` can make the same
# requests again. None on the command line means "not given".
REQUEST_DEFAULTS: dict = {
    "model": DEFAULT_MODEL,
    "max_tokens": 16000,
    "effort": None,
    "system": None,
    "cache_ttl": "1h",
    "json_schema": None,
}
PATH_SETTINGS = ("system", "json_schema")

PROJECT_KEY = "ANTHROPIC_API_KEY_FREE_BREAKFAST"
AUTH_HINT = (
    f"no usable credentials -- export ANTHROPIC_API_KEY or {PROJECT_KEY}, "
    "or run `ant auth login`"
)

# The key is never logged or stored, and the state file holds no secret.
# This is the backstop for the paths we do not
# control: an error body, a proxy that echoes a header, a key pasted into a
# prompt file. Everything printed goes through it.
_SECRET = re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{8,}")


def _redact(text: str) -> str:
    return _SECRET.sub("sk-ant-***", text)


def _log(msg: str) -> None:
    print(_redact(msg), file=sys.stderr)


def _client() -> anthropic.Anthropic:
    """Construction never fails for want of a key: the SDK resolves
    credentials lazily at the first request, raising TypeError there. That is
    what `_is_auth_error` and the handlers in `main` are for.

    The SDK's own sources win: PROJECT_KEY is handed over only when
    ANTHROPIC_API_KEY is unset."""
    key = os.environ.get(PROJECT_KEY)
    if key and not os.environ.get("ANTHROPIC_API_KEY"):
        return anthropic.Anthropic(api_key=key)
    return anthropic.Anthropic()


def _is_auth_error(exc: BaseException) -> bool:
    if isinstance(exc, anthropic.AuthenticationError):
        return True
    return isinstance(exc, TypeError) and "authentication method" in str(exc)


def _is_transient(exc: BaseException) -> bool:
    """A failure worth waiting out: the network, a rate limit, an overload or
    any other 5xx. The SDK has already retried it twice by now."""
    if isinstance(exc, anthropic.APIConnectionError):
        return True
    return isinstance(exc, anthropic.APIStatusError) and (
        exc.status_code == 429 or exc.status_code >= 500
    )


def _write_atomic(path: Path, text: str) -> None:
    """Write beside the target, then rename over it: a reader sees the old
    file or the new one, never half of either."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


# --------------------------------------------------------------------------
# state -- so an interrupted poll never loses the batch id
# --------------------------------------------------------------------------


def _history() -> list[dict]:
    """Every submission recorded here, oldest first. A file that does not
    parse is refused rather than treated as empty: the next write would
    otherwise replace every recorded id with one."""
    if not STATE.exists():
        return []
    try:
        hist = json.loads(STATE.read_text())
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"{STATE} does not parse ({exc}). It records every batch id "
            "submitted from here, so it is left as it is: repair it, or move "
            "it aside to start a fresh record."
        ) from exc
    if not isinstance(hist, list):
        raise SystemExit(f"{STATE} is not a JSON list; repair it or move it aside")
    return hist


@contextlib.contextmanager
def _state_lock() -> Iterator[None]:
    """Serialise read-modify-write of the state file across processes, so two
    sessions submitting at once both keep their entries."""
    with STATE_LOCK.open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _remember(entry: dict) -> None:
    with _state_lock():
        hist = _history()
        hist.append(entry)
        _write_atomic(STATE, json.dumps(hist, indent=2) + "\n")


def _entry(batch_id: str) -> dict | None:
    return next((e for e in reversed(_history()) if e["id"] == batch_id), None)


def _group_of(entry: dict) -> str:
    return entry.get("group", entry["id"])


def _targets(args: argparse.Namespace) -> list[str]:
    """The batch ids a command acts on: the id given; else the newest
    submission with `--label`; else the newest submission. A submission split
    with `--split` is several batches, and all of them are returned."""
    if getattr(args, "batch_id", None):
        return [args.batch_id]
    hist = _history()
    label = getattr(args, "label", None)
    if label:
        hist = [e for e in hist if e.get("label") == label]
    if not hist:
        which = f"labelled {label!r}" if label else "recorded"
        raise SystemExit(f"no batch id given and none {which} in {STATE}")
    last = hist[-1]
    group = _group_of(last)
    ids = [e["id"] for e in hist if _group_of(e) == group]
    if not label:
        tag = f", label {last['label']!r}" if last.get("label") else ""
        _log(
            f"using {group} ({_describe(last)}{tag}), the newest submission "
            "from this checkout -- pass an id or --label to pick another"
        )
    return ids


def _describe(entry: dict) -> str:
    if entry.get("files"):
        return "files " + " ".join(entry["files"])
    return entry.get("input") or "?"


# --------------------------------------------------------------------------
# building requests
# --------------------------------------------------------------------------


def _read_input(path: Path) -> list[dict]:
    text = path.read_text()
    if path.suffix == ".json":
        try:
            doc = json.loads(text)
        except json.JSONDecodeError:
            doc = None  # not one document: read it as JSONL below
        if isinstance(doc, dict):
            doc = [doc]
        if isinstance(doc, list):
            if not all(isinstance(o, dict) for o in doc):
                raise SystemExit(f"{path}: every array element must be an object")
            return doc
    if path.suffix in (".jsonl", ".json"):
        objs = []
        for lineno, raw in enumerate(text.splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                objs.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{lineno}: bad JSON: {exc}") from exc
        return objs
    return [{"prompt": ln} for ln in text.splitlines() if ln.strip()]


def _id_for(path: str) -> str:
    cid = re.sub(r"[^A-Za-z0-9_-]", "_", path)
    if len(cid) > 64:
        digest = hashlib.sha1(path.encode()).hexdigest()[:8]
        cid = f"{cid[:55]}-{digest}"
    return cid


def _read_files(patterns: list[str], template: str | None, cwd: str) -> list[dict]:
    """One request per file matching any pattern, in path order, globbed from
    `cwd` so a retry from elsewhere finds the same files under the same ids."""
    text = Path(template).read_text() if template else DEFAULT_TEMPLATE
    paths = sorted(
        {
            p
            for pat in patterns
            for p in glob.glob(pat, root_dir=cwd, recursive=True)  # noqa: PTH207 -- cwd-relative names, an absolute pattern
            if (Path(cwd) / p).is_file()
        }
    )
    if not paths:
        raise SystemExit(f"no files match {' '.join(patterns)} under {cwd}")
    objs = []
    for p in paths:
        content = (Path(cwd) / p).read_text()
        # {path} first, so braces in the file's content are never touched.
        prompt = text.replace("{path}", p).replace("{content}", content)
        objs.append({"custom_id": _id_for(p), "prompt": prompt})
    return objs


def _source(args: argparse.Namespace, entry: dict | None = None) -> dict:
    """Where the prompts come from, as recorded in the state file: the
    command line's `input` or `--files`, else (for `retry`) the entry's."""
    if getattr(args, "files", None):
        return {
            "files": args.files,
            "template": str(Path(args.template).resolve()) if args.template else None,
            "cwd": str(Path.cwd()),
        }
    if getattr(args, "input", None):
        return {"input": str(Path(args.input).resolve())}
    if entry and entry.get("files"):
        return {k: entry.get(k) for k in ("files", "template", "cwd")}
    if entry and entry.get("input"):
        return {"input": entry["input"]}
    raise SystemExit("no input recorded for this batch -- pass --input or --files")


def _load(source: dict) -> list[dict]:
    if source.get("files"):
        return _read_files(
            source["files"], source.get("template"), source.get("cwd") or "."
        )
    path = Path(source["input"])
    if not path.exists():
        raise SystemExit(f"input {path} is gone -- pass --input or --files")
    return _read_input(path)


def _settle(args: argparse.Namespace, recorded: dict | None = None) -> None:
    """Fill each request flag not given on the command line: from the
    recorded settings when retrying, else from REQUEST_DEFAULTS."""
    recorded = recorded or {}
    for key, default in REQUEST_DEFAULTS.items():
        if getattr(args, key, None) is not None:
            continue
        value = recorded.get(key, default)
        if key in PATH_SETTINGS and value is not None:
            value = Path(value)
        setattr(args, key, value)


def _settings(args: argparse.Namespace) -> dict:
    out = {}
    for key in REQUEST_DEFAULTS:
        value = getattr(args, key)
        if key in PATH_SETTINGS and value is not None:
            value = str(Path(value).resolve())
        out[key] = value
    return out


def _shared_system(path: Path | None, ttl: str) -> list[dict]:
    """The shared prefix, marked for caching so every request after the first
    reads it instead of paying for it.

    The TTL defaults to 1h here, against the API's own 5m default, because a
    batch is usually processed over more than five minutes -- a 5m entry would
    expire mid-batch and be rewritten repeatedly. The cheap keep-alive for
    that (re-sending with `max_tokens: 0`) is rejected inside a batch, so the
    longer TTL is the only lever. It costs 2x the input rate to write instead
    of 1.25x, and pays for itself from the third read."""
    if path is None:
        return []
    control: dict = {"type": "ephemeral"}
    if ttl != "5m":  # omit for 5m: that is the API's default and always valid
        control["ttl"] = ttl
    return [{"type": "text", "text": path.read_text(), "cache_control": control}]


def _find_key(node, key: str, where: str = "schema") -> str | None:
    """The path of the first `key` in a JSON document, or None."""
    if isinstance(node, dict):
        if key in node:
            return where
        items = ((f"{where}.{k}", v) for k, v in node.items())
    elif isinstance(node, list):
        items = ((f"{where}[{i}]", v) for i, v in enumerate(node))
    else:
        return None
    for sub, value in items:
        if found := _find_key(value, key, sub):
            return found
    return None


def _output_format(path: Path | None) -> dict | None:
    """Load `--json-schema`. Accepts either a bare JSON Schema document or a
    ready-made `{"type": "json_schema", "schema": ...}` format object, so a
    schema file is useful on its own."""
    if path is None:
        return None
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path}: bad JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise SystemExit(f"{path}: expected a JSON object")

    fmt = (
        doc
        if doc.get("type") == "json_schema"
        else {
            "type": "json_schema",
            "schema": doc,
        }
    )
    schema = fmt.get("schema")
    if not isinstance(schema, dict):
        raise SystemExit(f"{path}: no 'schema' object found")
    # Refuse, unlike the warning below: the API rejects `$comment` at any
    # depth, and it would fail every request of a batch rather than here.
    if where := _find_key(schema, "$comment"):
        raise SystemExit(
            f"{path}: '$comment' at {where} -- the API's structured-output"
            " schema rejects it; move the note elsewhere"
        )
    # Warn rather than refuse: the exact requirement is the API's to enforce,
    # and a stale check here would block a schema that actually works.
    if schema.get("additionalProperties") is not False or "required" not in schema:
        _log(
            f"  note            {path} root has no 'additionalProperties': false"
            " or no 'required' -- the API may reject it"
        )
    return fmt


def _with_ids(objs: list[dict]) -> list[dict]:
    """Stamp on the custom_id each object will be submitted under. Positional
    ids are derived from the input order, so `retry` can match a result back
    to its input line as long as the file has not been reordered."""
    stamped = []
    for i, obj in enumerate(objs):
        copy = dict(obj)
        copy["custom_id"] = str(obj.get("custom_id") or f"req-{i:06d}")
        stamped.append(copy)
    return stamped


def _build(objs: list[dict], args: argparse.Namespace) -> list[Request]:
    shared = _shared_system(args.system, args.cache_ttl)
    fmt = _output_format(args.json_schema)
    requests: list[Request] = []
    seen: set[str] = set()

    for obj in _with_ids(objs):
        cid = obj["custom_id"]
        if not CUSTOM_ID.match(cid):
            raise SystemExit(
                f"custom_id {cid!r} is not 1-64 letters, digits, '_' or '-'"
            )
        if cid in seen:
            raise SystemExit(f"duplicate custom_id {cid!r} -- they must be unique")
        seen.add(cid)

        if "messages" in obj:
            messages = obj["messages"]
        elif "prompt" in obj:
            messages = [{"role": "user", "content": obj["prompt"]}]
        else:
            raise SystemExit(f"request {cid}: needs a 'prompt' or 'messages' key")

        params: dict = {
            "model": obj.get("model", args.model),
            "max_tokens": int(obj.get("max_tokens", args.max_tokens)),
            "messages": messages,
        }

        # Shared cached prefix first, per-request text after, so the cacheable
        # prefix stays byte-identical across the batch.
        blocks = [*shared]
        if obj.get("system"):
            blocks.append({"type": "text", "text": obj["system"]})
        if blocks:
            params["system"] = blocks

        # effort and format share output_config, so build it once.
        output_config: dict = {}
        effort = obj.get("effort", args.effort)
        if effort:
            output_config["effort"] = effort
        per_request = obj.get("json_schema")
        if per_request is not None:
            output_config["format"] = {"type": "json_schema", "schema": per_request}
        elif fmt is not None:
            output_config["format"] = fmt
        if output_config:
            params["output_config"] = output_config

        requests.append(
            Request(
                custom_id=cid,
                params=MessageCreateParamsNonStreaming(**params),
            )
        )

    if not requests:
        raise SystemExit("no requests to submit")
    return requests


def _parts(requests: list[Request], split: bool) -> list[list[Request]]:
    """Cut the requests into batches within the per-batch caps, in order.
    Server-side the size cap comes back as an opaque request-too-large error,
    so it is measured here, where the message can say which limit it is."""
    parts: list[list[Request]] = [[]]
    size = 0
    for r in requests:
        n = len(json.dumps(r).encode("utf-8")) + 2
        if n > MAX_BYTES:
            raise SystemExit(f"request {r['custom_id']} alone is over the size cap")
        if parts[-1] and (len(parts[-1]) >= MAX_REQUESTS or size + n > MAX_BYTES):
            parts.append([])
            size = 0
        parts[-1].append(r)
        size += n
    if len(parts) > 1 and not split:
        raise SystemExit(
            f"{len(requests)} requests are over one batch's caps ({MAX_REQUESTS} "
            f"requests, {MAX_BYTES / 1e6:.0f} MB) -- pass --split to submit them "
            f"as {len(parts)} batches"
        )
    return parts


# --------------------------------------------------------------------------
# cost
# --------------------------------------------------------------------------


def _cost(model: str, usage: dict[str, int], fallback: str = "") -> float | None:
    """Batch-rate dollars for one request's usage, or None when neither the
    model nor the fallback has a price here."""
    key = model if model in PRICES else fallback
    if key not in PRICES:
        return None
    rate_in, rate_out = PRICES[key]
    read = usage.get("cache_read_input_tokens", 0)
    write_5m = usage.get("cache_write_5m", 0)
    write_1h = usage.get("cache_write_1h", 0)
    prompt = usage.get("input_tokens", 0) + read + write_5m + write_1h
    tier = LONG_PROMPT.get(key)
    if tier and prompt > tier[0]:
        rate_in, rate_out = tier[1]
    dollars = (
        usage.get("input_tokens", 0) * rate_in
        + read * rate_in * CACHE_READ.get(key, CACHE_READ_DEFAULT)
        + write_5m * rate_in * CACHE_WRITE["5m"]
        + write_1h * rate_in * CACHE_WRITE["1h"]
        + usage.get("output_tokens", 0) * rate_out
    )
    return dollars / 1e6 * BATCH_DISCOUNT


def _count(client: anthropic.Anthropic, params: dict) -> int:
    kwargs = {"model": params["model"], "messages": params["messages"]}
    if "system" in params:
        kwargs["system"] = params["system"]
    return client.messages.count_tokens(**kwargs).input_tokens


def _rough(params: dict) -> int:
    """Offline stand-in for `_count`: ~4 characters per token. Good enough to
    catch an order-of-magnitude mistake, not to price a run."""
    text = json.dumps(params["messages"]) + json.dumps(params.get("system", ""))
    return len(text) // 4


def _counter(client: anthropic.Anthropic):
    """`_count`, falling back to `_rough` for good on the first auth or
    connection failure. Returns the counting function and a flag object whose
    `exact` says whether every count so far came from the API."""

    class State:
        exact = True

    def count(params: dict) -> int:
        if State.exact:
            try:
                return _count(client, params)
            except (TypeError, anthropic.APIConnectionError) as exc:
                if not _is_auth_error(exc) and not isinstance(
                    exc, anthropic.APIConnectionError
                ):
                    raise
            except anthropic.AuthenticationError:
                pass
            State.exact = False
        return _rough(params)

    return count, State


def _estimate(
    client: anthropic.Anthropic,
    requests: list[Request],
    sample: int,
    shared: list[dict],
    ttl: str,
) -> tuple[float | None, list[str]]:
    """Exact token counts on an evenly spread sample, extrapolated, priced
    per request at that request's model. Printed before anything is spent;
    `--dry-run` stops here.

    Returns the worst-case all-in cost -- what `--max-spend` gates on -- and
    the models carrying no price here (the cost is None when there are any).
    The worst case has every request write the shared cache block rather than
    read it: inside a batch a hit is best-effort, and requests processed
    together can all miss."""
    n = len(requests)
    k = max(1, min(sample, n))
    step = max(1, n // k)
    picked = list(range(0, n, step))[:k]
    count, counting = _counter(client)
    counts = [count(requests[i]["params"]) for i in picked]
    mean_in = sum(counts) / len(counts)

    shared_tokens = 0
    first = requests[0]["params"]
    if shared:
        probe = [{"role": "user", "content": "."}]
        base = {"model": first["model"], "messages": probe}
        shared_tokens = max(0, count({**base, "system": shared}) - count(base))
    shared_tokens = min(shared_tokens, int(mean_in))
    uncached = int(mean_in) - shared_tokens

    models = Counter(r["params"]["model"] for r in requests)
    unknown = sorted(m for m in models if m not in PRICES)
    low = high = 0.0
    write_key = f"cache_write_{ttl}"
    for r in requests:
        p = r["params"]
        best = _cost(
            p["model"],
            {"input_tokens": uncached, "cache_read_input_tokens": shared_tokens},
        )
        worst = _cost(
            p["model"],
            {
                "input_tokens": uncached,
                write_key: shared_tokens,
                "output_tokens": p["max_tokens"],
            },
        )
        low += best or 0.0
        high += worst or 0.0
    out_cap = sum(r["params"]["max_tokens"] for r in requests)

    _log(f"  requests        {n}")
    for model, m in models.most_common():
        _log(f"  model           {model} x{m}")
    how = "counted" if counting.exact else "guessed offline"
    _log(f"  sampled         {len(counts)} {how} ({min(counts)}-{max(counts)} tokens)")
    _log(f"  est. input      {int(mean_in * n):,} tokens (mean {mean_in:.0f})")
    if shared:
        _log(f"  shared prefix   {shared_tokens:,} tokens, cached ({ttl} TTL)")
    _log(f"  output ceiling  {out_cap:,} tokens (sum of max_tokens)")
    if unknown:
        _log(f"  cost            unknown -- no price on file for {', '.join(unknown)}")
    else:
        _log(f"  cost            ${low:.2f} input at best, up to ${high:.2f} all-in")
        _log("                  (batch rates; the ceiling has every cache read miss)")
    thin = min(r["params"]["max_tokens"] for r in requests)
    if thin < THIN_MAX_TOKENS:
        _log(f"  note            max_tokens {thin:,} is tight: thinking counts against")
        _log("                  it, so a reply can be cut off before its text")
    if not counting.exact:
        _log(f"  note            {AUTH_HINT};")
        _log("                  the estimate above is a 4-chars-per-token guess")
    return (None if unknown else high), unknown


def _check_spend(
    args: argparse.Namespace,
    requests: list[Request],
    high: float | None,
    unknown: list[str],
) -> str | None:
    """`--max-spend` gates on the worst case, so a run that clears it cannot
    overspend whatever the model does. A model with no price cannot be
    bounded, so it is a breach too. Returns the breach message, or None."""
    if not args.max_spend:
        return None
    if high is None:
        return (
            f"no price on file for {', '.join(unknown)}, so the worst case "
            f"cannot be bounded against the ${args.max_spend:.2f} --max-spend "
            "ceiling.\nAdd its rates to PRICES in this script, or pass "
            "--max-spend 0 to submit without a ceiling."
        )
    if high <= args.max_spend:
        return None
    per = max(r["params"]["max_tokens"] for r in requests)
    return (
        f"worst case ${high:.2f} exceeds the ${args.max_spend:.2f} --max-spend "
        f"ceiling.\nThat is a ceiling, not a forecast: it assumes all "
        f"{len(requests)} requests emit their full {per:,} max_tokens and miss "
        f"the cache.\nLower --max-tokens to what the replies actually need, cut "
        f"the request count, raise --max-spend, or pass --max-spend 0 to disable."
    )


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------


def _confirm(args: argparse.Namespace, n: int, parts: int) -> None:
    if args.yes:
        return
    if not sys.stdin.isatty():
        raise SystemExit("refusing to spend money unattended -- pass --yes")
    batches = f" as {parts} batches" if parts > 1 else ""
    reply = input(f"submit {n} requests{batches}? [y/N] ").strip().lower()
    if reply not in ("y", "yes"):
        raise SystemExit("aborted")


def _abbrev(obj, limit: int = 600):
    """A request for display: every long string cut short, so a dry run does
    not print a whole shared system prompt."""
    if isinstance(obj, str) and len(obj) > limit:
        return f"{obj[:limit]}... [{len(obj):,} chars]"
    if isinstance(obj, dict):
        return {k: _abbrev(v, limit) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_abbrev(v, limit) for v in obj]
    return obj


def _submit(
    args: argparse.Namespace,
    requests: list[Request],
    source: dict,
    parent: str | None = None,
) -> list[str]:
    """Estimate, gate, confirm, and submit; returns the batch ids, one per
    part (none on a dry run)."""
    client = _client()
    shared = _shared_system(args.system, args.cache_ttl)
    high, unknown = _estimate(
        client, requests, args.count_sample, shared, args.cache_ttl
    )
    parts = _parts(requests, args.split)
    if len(parts) > 1:
        _log(f"  batches         {len(parts)} (--split)")
    breach = _check_spend(args, requests, high, unknown)

    if args.dry_run:
        if breach:
            _log(f"\nwould be REFUSED: {breach}")
        _log("\n--dry-run: nothing submitted. First request:")
        print(_redact(json.dumps(_abbrev(requests[0]), indent=2)))
        return []
    if breach:
        raise SystemExit(breach)

    _confirm(args, len(requests), len(parts))
    settings = _settings(args)
    structured = any("format" in r["params"].get("output_config", {}) for r in requests)
    ids: list[str] = []
    for k, part in enumerate(parts):
        batch = client.messages.batches.create(requests=part)
        entry = {
            "id": batch.id,
            "created_at": str(batch.created_at),
            "requests": len(part),
            "models": sorted({r["params"]["model"] for r in part}),
            "label": args.label,
            **source,
            "settings": settings,
            "structured": structured,
        }
        if ids:
            entry["group"] = ids[0]
        if len(parts) > 1:
            entry["part"] = f"{k + 1}/{len(parts)}"
        if parent:
            entry["parent"] = parent
        _remember(entry)
        ids.append(batch.id)
        _log(f"submitted {batch.id} ({len(part)} requests, {batch.processing_status})")
    _log(f"recorded in {STATE}")
    return ids


def cmd_submit(args: argparse.Namespace) -> list[str]:
    if bool(args.input) == bool(args.files):
        raise SystemExit("give either an input file or --files, not both or neither")
    _settle(args)
    source = _source(args)
    return _submit(args, _build(_load(source), args), source)


def _retrieve(client: anthropic.Anthropic, batch_id: str):
    try:
        return client.messages.batches.retrieve(batch_id)
    except anthropic.NotFoundError as exc:
        raise SystemExit(f"no such batch: {batch_id}") from exc


# A request that failed for one of these reasons fails again on resubmission:
# the request itself is wrong, or the credential is. Everything else -- an
# overload, a 5xx, an expiry -- is worth another attempt.
PERMANENT = ("invalid_request", "permission", "not_found", "authentication")


def _error_kind(err) -> str:
    """The error classification, probed at both nestings: the batch result
    wraps an error *response* (`{type: "error", error: {type: ...}}`), so the
    useful string can be one or two levels down depending on SDK version."""
    inner = getattr(err, "error", None)
    return getattr(inner, "type", None) or getattr(err, "type", "") or ""


def _failures(
    client: anthropic.Anthropic, batch_id: str, args: argparse.Namespace
) -> tuple[set[str], list[tuple[str, str]]]:
    """Split an ended batch's results into those to resubmit and those
    skipped, with why."""
    retry: set[str] = set()
    skipped: list[tuple[str, str]] = []
    for result in client.messages.batches.results(batch_id):
        kind = result.result.type
        cid = result.custom_id
        if kind == "succeeded":
            if args.truncated and result.result.message.stop_reason == "max_tokens":
                retry.add(cid)
            continue
        if kind == "errored":
            etype = _error_kind(result.result.error)
            if any(marker in etype for marker in PERMANENT):
                skipped.append((cid, f"{etype} -- it will fail again, fix it"))
                continue
        if kind == "canceled" and not args.include_canceled:
            skipped.append((cid, "canceled (--include-canceled to resubmit)"))
            continue
        retry.add(cid)
    return retry, skipped


def cmd_retry(args: argparse.Namespace) -> None:
    client = _client()
    ids = _targets(args)
    for batch_id in ids:
        batch = _retrieve(client, batch_id)
        if batch.processing_status != "ended":
            raise SystemExit(f"{batch_id} is {batch.processing_status}, not ended")

    entry = _entry(ids[0]) or {}
    recorded = entry.get("settings") or {
        k: v for k, v in (("model", entry.get("model")),) if v
    }
    if args.truncated and args.max_tokens is None:
        _log(
            "  note            --truncated without --max-tokens resubmits at the "
            "same cap; most will be cut off again"
        )
    _settle(args, recorded)
    if args.label is None:
        args.label = entry.get("label")
    source = _source(args, entry)

    retry: set[str] = set()
    for batch_id in ids:
        found, skipped = _failures(client, batch_id, args)
        retry |= found
        for cid, why in skipped:
            _log(f"  skipping {cid}: {why}")
    if not retry:
        _log(f"nothing to retry in {' '.join(ids)}")
        return

    objs = [o for o in _with_ids(_load(source)) if o["custom_id"] in retry]
    missing = retry - {o["custom_id"] for o in objs}
    if missing:
        raise SystemExit(
            f"{len(missing)} failed ids are not in the input "
            f"(e.g. {sorted(missing)[:3]}) -- was it edited or reordered?"
        )

    _log(f"retrying {len(objs)} requests from {' '.join(ids)}")
    _submit(args, _build(objs, args), source, parent=_group_of(entry or {"id": ids[0]}))


def cmd_status(args: argparse.Namespace) -> None:
    client = _client()
    for batch_id in _targets(args):
        batch = _retrieve(client, batch_id)
        c = batch.request_counts
        print(f"{batch.id}  {batch.processing_status}")
        print(
            f"  processing={c.processing} succeeded={c.succeeded} "
            f"errored={c.errored} canceled={c.canceled} expired={c.expired}"
        )
        print(f"  created={batch.created_at} ended={batch.ended_at}")


def _poll(args: argparse.Namespace, client: anthropic.Anthropic, ids: list[str]):
    """Wait until every batch has ended. A transient API error is logged and
    waited out with a growing delay, since a poll can run for a day; only
    POLL_MAX_FAILURES of them in a row give up, and the batches run on."""
    started = time.monotonic()
    pending = list(ids)
    failures = 0
    while pending:
        delay = args.interval
        try:
            batch = _retrieve(client, pending[0])
        except Exception as exc:
            if not _is_transient(exc):
                raise
            failures += 1
            if failures > POLL_MAX_FAILURES:
                raise SystemExit(
                    f"gave up polling after {failures - 1} errors in a row "
                    f"(last: {exc}). The batch is unaffected -- collect it later "
                    f"with `results {pending[0]} --wait`."
                ) from exc
            delay = min(args.interval * 2**failures, POLL_MAX_DELAY)
            _log(f"  poll failed ({type(exc).__name__}); retrying in {delay}s")
        else:
            failures = 0
            if batch.processing_status == "ended":
                pending.pop(0)
                continue
            c = batch.request_counts
            waited = int(time.monotonic() - started)
            more = f" (+{len(pending) - 1} more batches)" if len(pending) > 1 else ""
            _log(
                f"  [{waited:>5}s] {batch.id} {batch.processing_status}: "
                f"processing={c.processing} ok={c.succeeded} err={c.errored}{more}"
            )
        waited = int(time.monotonic() - started)
        if args.timeout and waited > args.timeout:
            raise SystemExit(
                f"still running after {args.timeout}s. The batch is unaffected "
                f"-- collect it later with `results {pending[0]} --wait`."
            )
        time.sleep(delay)


def _cache_writes(usage, ttl: str) -> dict[str, int]:
    """Split cache-write tokens by TTL, since the two bill differently. The
    API reports the breakdown under `usage.cache_creation`; when it is absent
    (older SDK, or no cached block) attribute the total to the TTL we asked
    for, which is the one the request actually carried."""
    created = getattr(usage, "cache_creation", None)
    if created is not None:
        return {
            "cache_write_5m": getattr(created, "ephemeral_5m_input_tokens", 0) or 0,
            "cache_write_1h": getattr(created, "ephemeral_1h_input_tokens", 0) or 0,
        }
    total = getattr(usage, "cache_creation_input_tokens", 0) or 0
    key = "cache_write_1h" if ttl == "1h" else "cache_write_5m"
    return {"cache_write_5m": 0, "cache_write_1h": 0, key: total}


def _collect(
    client: anthropic.Anthropic, batch_id: str, out: Path, quiet: bool = False
) -> None:
    """Write one ended batch's results to `out` (`-` for stdout) and log the
    summary. A file is written under a temporary name and renamed into place
    whole, so a failure partway leaves no truncated file posing as done."""
    entry = _entry(batch_id) or {}
    models = entry.get("models") or [entry.get("model", "")]
    fallback = models[0] if len(models) == 1 else ""
    ttl = (entry.get("settings") or {}).get("cache_ttl") or "1h"
    structured = entry.get("structured", False)

    seen: Counter = Counter()
    totals: Counter = Counter()
    spend = 0.0
    to_stdout = out == Path("-")
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")

    try:
        with contextlib.ExitStack() as stack:
            fh = sys.stdout if to_stdout else stack.enter_context(tmp.open("w"))
            for result in client.messages.batches.results(batch_id):
                kind = result.result.type
                seen[kind] += 1
                record: dict = {"custom_id": result.custom_id, "status": kind}

                if kind == "succeeded":
                    msg = result.result.message
                    record["text"] = "".join(
                        b.text for b in msg.content if b.type == "text"
                    )
                    record["stop_reason"] = msg.stop_reason
                    record["model"] = msg.model
                    usage = {
                        field: getattr(msg.usage, field, 0) or 0
                        for field in (
                            "input_tokens",
                            "output_tokens",
                            "cache_creation_input_tokens",
                            "cache_read_input_tokens",
                        )
                    }
                    usage.update(_cache_writes(msg.usage, ttl))
                    record["usage"] = usage
                    totals.update(usage)
                    spend += _cost(msg.model, usage, fallback) or 0.0
                    if msg.stop_reason == "max_tokens":
                        seen["truncated"] += 1
                    elif msg.stop_reason == "refusal":
                        details = getattr(msg, "stop_details", None)
                        record["stop_details"] = (
                            details.to_dict() if hasattr(details, "to_dict") else None
                        )
                        seen["refused"] += 1
                    if structured and msg.stop_reason != "refusal":
                        try:
                            json.loads(record["text"])
                        except json.JSONDecodeError as exc:
                            record["json_error"] = str(exc)
                            seen["invalid_json"] += 1
                elif kind == "errored":
                    err = result.result.error
                    record["error"] = (
                        err.to_dict() if hasattr(err, "to_dict") else str(err)
                    )

                fh.write(_redact(json.dumps(record)) + "\n")
        if not to_stdout:
            tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)

    if quiet:
        return
    _log(f"\n{batch_id}")
    for kind in ("succeeded", "errored", "canceled", "expired"):
        if seen[kind]:
            _log(f"  {kind:<12} {seen[kind]}")
    if seen["truncated"]:
        _log(
            f"  truncated    {seen['truncated']} (hit max_tokens -- "
            "`retry --truncated --max-tokens N`)"
        )
    if seen["refused"]:
        _log(f"  refused      {seen['refused']}")
    if seen["invalid_json"]:
        _log(f"  invalid JSON {seen['invalid_json']} (marked json_error)")
    if totals:
        writes = totals["cache_write_5m"] + totals["cache_write_1h"]
        _log(
            f"  tokens       {totals['input_tokens']:,} uncached in, "
            f"{totals['cache_read_input_tokens']:,} cache reads, "
            f"{writes:,} cache writes / {totals['output_tokens']:,} out"
        )
        _log(f"  spend        ${spend:.2f} at batch rates")
    if not to_stdout:
        _log(f"  written      {out}")


def _default_out(batch_id: str) -> Path:
    RESULTS.mkdir(exist_ok=True)
    return RESULTS / f"{batch_id}.jsonl"


def _collect_all(
    args: argparse.Namespace, client: anthropic.Anthropic, ids: list[str]
) -> None:
    if args.out is not None and len(ids) > 1 and args.out != Path("-"):
        raise SystemExit(
            f"-o names one file, and this submission is {len(ids)} batches -- "
            "drop -o for one file each, or `merge -o` for one file of all"
        )
    for batch_id in ids:
        _collect(client, batch_id, args.out or _default_out(batch_id))


def cmd_results(args: argparse.Namespace) -> None:
    client = _client()
    ids = _targets(args)
    if args.wait:
        _poll(args, client, ids)
    for batch_id in ids:
        batch = _retrieve(client, batch_id)
        if batch.processing_status != "ended":
            raise SystemExit(
                f"{batch_id} is {batch.processing_status}, not ended -- "
                "pass --wait, or run `status`"
            )
    _collect_all(args, client, ids)


def cmd_run(args: argparse.Namespace) -> None:
    ids = cmd_submit(args)
    if not ids:
        return
    _log("polling...")
    client = _client()
    _poll(args, client, ids)
    _collect_all(args, client, ids)


# A merged record's standing: a later attempt replaces an earlier one unless
# it is worse, and nothing replaces a clean success.
def _rank(record: dict) -> int:
    if record["status"] != "succeeded":
        return 0
    if record.get("stop_reason") in ("max_tokens", "refusal") or "json_error" in record:
        return 1
    return 2


def _family(batch_id: str) -> list[dict]:
    """The submission a batch belongs to and every retry made from it (and
    from those), oldest first."""
    hist = _history()
    by_id = {e["id"]: e for e in hist}
    if batch_id not in by_id:
        raise SystemExit(f"{batch_id} is not recorded in {STATE}")
    root = by_id[batch_id]
    while root.get("parent") in by_id:
        root = by_id[root["parent"]]
    groups = {_group_of(root)}
    family = []
    for e in hist:  # a retry is always recorded after what it retries
        if _group_of(e) in groups or e.get("parent") in groups:
            groups.add(_group_of(e))
            family.append(e)
    return family


def cmd_merge(args: argparse.Namespace) -> None:
    client = _client()
    family = _family(_targets(args)[0])
    merged: dict[str, dict] = {}
    replaced = 0
    for e in family:
        path = RESULTS / f"{e['id']}.jsonl"
        if not path.exists():
            batch = _retrieve(client, e["id"])
            if batch.processing_status != "ended":
                raise SystemExit(f"{e['id']} is {batch.processing_status}, not ended")
            _collect(client, e["id"], _default_out(e["id"]), quiet=True)
        for line in path.read_text().splitlines():
            record = json.loads(line)
            cid = record["custom_id"]
            old = merged.get(cid)
            if old is None:
                merged[cid] = record
            elif _rank(old) < 2 and _rank(record) >= _rank(old):
                merged[cid] = record
                replaced += 1

    out = args.out or (RESULTS / f"{_group_of(family[0])}.merged.jsonl")
    text = "".join(_redact(json.dumps(r)) + "\n" for r in merged.values())
    if out == Path("-"):
        sys.stdout.write(text)
    else:
        _write_atomic(out, text)
    ranks = Counter(_rank(r) for r in merged.values())
    _log(f"\n{len(family)} batches, {len(merged)} requests")
    _log(f"  clean        {ranks[2]}")
    _log(f"  cut/refused  {ranks[1]} (truncated, refused or unparseable)")
    _log(f"  failed       {ranks[0]}")
    _log(f"  from retries {replaced}")
    if out != Path("-"):
        _log(f"  written      {out}")


def cmd_list(args: argparse.Namespace) -> None:
    labels = {e["id"]: e.get("label") for e in _history()}
    for i, batch in enumerate(_client().messages.batches.list()):
        if i >= args.limit:
            break
        c = batch.request_counts
        tag = f"  [{labels[batch.id]}]" if labels.get(batch.id) else ""
        print(
            f"{batch.id}  {batch.processing_status:<10} {batch.created_at}  "
            f"ok={c.succeeded} err={c.errored} proc={c.processing}{tag}"
        )


def cmd_cancel(args: argparse.Namespace) -> None:
    client = _client()
    for batch_id in _targets(args):
        batch = client.messages.batches.cancel(batch_id)
        print(f"{batch.id}  {batch.processing_status}")


# --------------------------------------------------------------------------
# cli
# --------------------------------------------------------------------------


def _add_source_flags(p: argparse.ArgumentParser, positional: bool) -> None:
    if positional:
        p.add_argument(
            "input",
            nargs="?",
            help="prompts, as .jsonl, a .json array, or one per line",
        )
    else:
        p.add_argument(
            "--input", help="the prompts file (default: the one recorded at submit)"
        )
    p.add_argument(
        "--files",
        nargs="+",
        metavar="GLOB",
        help="one request per matching file ('**' recurses); quote the globs",
    )
    p.add_argument(
        "--template",
        metavar="FILE",
        help="prompt for --files, with {path} and {content} filled in "
        f"(default: {DEFAULT_TEMPLATE!r})",
    )


def _add_request_flags(p: argparse.ArgumentParser, label: bool = True) -> None:
    p.add_argument("--model", help=f"default: {DEFAULT_MODEL}")
    p.add_argument("--max-tokens", type=int, help="default: 16000")
    p.add_argument(
        "--effort",
        choices=("low", "medium", "high", "xhigh", "max"),
        help="thinking depth and token spend (default: the model's own)",
    )
    p.add_argument(
        "--system", type=Path, help="file of shared system prompt, sent cached"
    )
    p.add_argument(
        "--cache-ttl",
        choices=("5m", "1h"),
        help="TTL for the --system cache block. 1h by default, against the "
        "API's 5m: a batch usually runs longer than 5m, and the cheap "
        "keep-alive is rejected inside a batch (writes cost 2x not 1.25x, "
        "and pay off from the third read)",
    )
    p.add_argument(
        "--json-schema",
        type=Path,
        metavar="FILE",
        help="constrain every reply to this JSON Schema (structured outputs). "
        "Takes a bare schema or a {type: json_schema, schema: ...} object; "
        "a per-request 'json_schema' key overrides it",
    )
    p.add_argument(
        "--count-sample",
        type=int,
        default=20,
        help="requests to token-count exactly for the estimate (default 20)",
    )
    p.add_argument(
        "--max-spend",
        type=float,
        default=10.0,
        metavar="USD",
        help="refuse to submit if the WORST CASE exceeds this, or cannot be "
        "priced (0 disables). The worst case assumes every request emits its "
        "full max_tokens and misses the cache, so lower --max-tokens before "
        "raising this (default: 10)",
    )
    p.add_argument(
        "--split",
        action="store_true",
        help="submit an input over one batch's caps as several batches",
    )
    p.add_argument("--dry-run", action="store_true", help="estimate, submit nothing")
    p.add_argument("--yes", action="store_true", help="skip the confirmation")
    if label:
        p.add_argument(
            "--label",
            help="name this submission, so later commands can pick it with "
            "--label rather than relying on 'the newest'",
        )


def _add_select_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("batch_id", nargs="?", help="default: the newest submission")
    p.add_argument("--label", help="the newest submission given this label")


def _add_poll_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--interval", type=int, default=30, help="seconds between polls")
    p.add_argument(
        "--timeout",
        type=int,
        default=0,
        help="give up waiting after N seconds (0 = wait; the batch runs on)",
    )


OUT_HELP = "results JSONL (default: results/<batch id>.jsonl here; - for stdout)"


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="batch.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_submit = sub.add_parser("submit", help="create a batch and return")
    _add_source_flags(p_submit, positional=True)
    _add_request_flags(p_submit)
    p_submit.set_defaults(func=cmd_submit)

    p_run = sub.add_parser("run", help="submit, poll to completion, collect")
    _add_source_flags(p_run, positional=True)
    _add_request_flags(p_run)
    _add_poll_flags(p_run)
    p_run.add_argument("-o", "--out", type=Path, help=OUT_HELP)
    p_run.set_defaults(func=cmd_run)

    p_retry = sub.add_parser(
        "retry",
        help="resubmit the failures of an ended submission, with its settings",
    )
    _add_select_flags(p_retry)
    _add_source_flags(p_retry, positional=False)
    _add_request_flags(p_retry, label=False)
    p_retry.add_argument(
        "--truncated",
        action="store_true",
        help="also resubmit replies that hit max_tokens (raise --max-tokens)",
    )
    p_retry.add_argument(
        "--include-canceled",
        action="store_true",
        help="also resubmit requests canceled before they ran",
    )
    p_retry.set_defaults(func=cmd_retry)

    p_status = sub.add_parser("status", help="one-shot status of a submission")
    _add_select_flags(p_status)
    p_status.set_defaults(func=cmd_status)

    p_results = sub.add_parser("results", help="collect an ended submission")
    _add_select_flags(p_results)
    p_results.add_argument("-o", "--out", type=Path, help=OUT_HELP)
    p_results.add_argument(
        "--wait", action="store_true", help="poll until it ends, then collect"
    )
    _add_poll_flags(p_results)
    p_results.set_defaults(func=cmd_results)

    p_merge = sub.add_parser(
        "merge",
        help="one results file for a submission and all its retries",
    )
    _add_select_flags(p_merge)
    p_merge.add_argument(
        "-o",
        "--out",
        type=Path,
        help="merged JSONL (default: results/<first batch id>.merged.jsonl; - "
        "for stdout)",
    )
    p_merge.set_defaults(func=cmd_merge)

    p_list = sub.add_parser("list", help="recent batches")
    p_list.add_argument("--limit", type=int, default=20)
    p_list.set_defaults(func=cmd_list)

    p_cancel = sub.add_parser("cancel", help="cancel a running submission")
    _add_select_flags(p_cancel)
    p_cancel.set_defaults(func=cmd_cancel)

    args = parser.parse_args()
    try:
        args.func(args)
    except TypeError as exc:
        # The SDK reports unresolvable credentials as a TypeError from deep in
        # the request path. Anything else is a real bug -- let it through.
        if not _is_auth_error(exc):
            raise
        raise SystemExit(AUTH_HINT) from exc
    except anthropic.AuthenticationError as exc:
        # Before APIStatusError, which is its base class.
        raise SystemExit(
            _redact(f"{AUTH_HINT} (the API rejected it: {exc.message})")
        ) from exc
    except anthropic.APIStatusError as exc:
        raise SystemExit(
            _redact(f"API error {exc.status_code}: {exc.message}")
        ) from exc
    except anthropic.APIConnectionError as exc:
        raise SystemExit(f"connection failed: {exc}") from exc
    except KeyboardInterrupt:
        raise SystemExit(
            "\ninterrupted -- any submitted batch is still running"
        ) from None


if __name__ == "__main__":
    main()
