"""Collect a rating-stratified sample of Codeforces users and their full submission
histories, for training the solve-probability model.

Codeforces asks API clients to make at most one call every two seconds, so this runs
for about an hour per thousand users. It is resumable: users already saved are skipped.

    uv run python -m dsa_ml.collect_codeforces --users 2000
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import time
from pathlib import Path

import httpx

API = "https://codeforces.com/api"
DATA = Path(__file__).resolve().parents[2] / "data" / "raw" / "codeforces"
# Codeforces' published limit is one call per two seconds; stay just above it.
CALL_GAP_SECONDS = 2.1
# Rating bands to sample evenly from, so strong and weak users are both represented.
BANDS = [
    (0, 1000),
    (1000, 1200),
    (1200, 1400),
    (1400, 1600),
    (1600, 1900),
    (1900, 2100),
    (2100, 2400),
    (2400, 4000),
]


class Client:
    def __init__(self) -> None:
        self.http = httpx.Client(
            timeout=60, headers={"User-Agent": "dsa-coach-mcp-research (solve-probability model)"}
        )
        self.last = 0.0

    def call(self, method: str, **params: object) -> object:
        for attempt in range(5):
            wait = self.last + CALL_GAP_SECONDS - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            try:
                response = self.http.get(f"{API}/{method}", params=params)
                body = response.json()
            except (httpx.HTTPError, ValueError):
                time.sleep(5 * (attempt + 1))
                continue
            if not isinstance(body, dict):
                time.sleep(5 * (attempt + 1))
                continue
            if body.get("status") == "OK" and "result" in body:
                return body["result"]
            comment = str(body.get("comment", ""))
            if "not found" in comment:
                raise LookupError(comment)
            # "Call limit exceeded" and temporary failures: back off and retry.
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"{method} failed after retries")


def sample_users(users: list[dict], per_band: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    chosen: list[str] = []
    for low, high in BANDS:
        band = [u["handle"] for u in users if low <= u.get("rating", 0) < high]
        rng.shuffle(band)
        chosen.extend(band[:per_band])
    return chosen


# Verdicts that say nothing about whether the user can solve the problem: still judging,
# a compile failure (CodeNet's loader drops these too), or a submission the judge ignored.
NOT_AN_ATTEMPT = {None, "TESTING", "COMPILATION_ERROR", "SKIPPED"}


def keep(submission: dict) -> dict | None:
    """The fields the model needs, or None for a submission that is not a real attempt.
    Every participant type counts: contest, virtual and practice submissions all show
    whether the user could solve the problem."""

    problem = submission.get("problem")
    if not isinstance(problem, dict) or submission.get("verdict") in NOT_AN_ATTEMPT:
        return None
    contest, index = problem.get("contestId"), problem.get("index")
    at = submission.get("creationTimeSeconds")
    if not isinstance(contest, int) or not isinstance(index, str) or not index:
        return None
    if not isinstance(at, int) or isinstance(at, bool):
        return None
    return {
        "problem": f"{contest}{index}",
        "accepted": submission["verdict"] == "OK",
        "at": at,
        "kind": (submission.get("author") or {}).get("participantType"),
    }


def write_atomic(path: Path, data: object, *, compress: bool = False) -> None:
    """Write JSON to a temporary file and rename it into place, so an interrupted run
    never leaves a half-written file that a resumed run would skip."""

    tmp = path.with_name(path.name + ".tmp")
    if compress:
        with gzip.open(tmp, "wt") as f:
            json.dump(data, f)
    else:
        tmp.write_text(json.dumps(data))
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--users", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    client = Client()
    (DATA / "users").mkdir(parents=True, exist_ok=True)

    problems_file = DATA / "problems.json"
    if not problems_file.exists():
        result = client.call("problemset.problems")
        if not isinstance(result, dict) or not isinstance(result.get("problems"), list):
            raise TypeError("problemset.problems returned an unexpected shape")
        write_atomic(problems_file, result["problems"])

    sample_file = DATA / "sample.json"
    if sample_file.exists():
        handles = json.loads(sample_file.read_text())
    else:
        rated = client.call("user.ratedList", activeOnly="false", includeRetired="false")
        handles = sample_users(rated, args.users // len(BANDS), args.seed)  # type: ignore[arg-type]
        write_atomic(sample_file, handles)
    print(f"{len(handles)} users sampled", flush=True)

    for i, handle in enumerate(handles, 1):
        out = DATA / "users" / f"{handle}.json.gz"
        if out.exists():
            continue
        try:
            rows = client.call("user.status", handle=handle)
        except LookupError:
            rows = []
        if not isinstance(rows, list):
            raise TypeError(f"user.status for {handle} returned an unexpected shape")
        kept = [k for s in rows if isinstance(s, dict) and (k := keep(s)) is not None]
        write_atomic(out, kept, compress=True)
        if i % 50 == 0:
            print(f"{i}/{len(handles)} users", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
