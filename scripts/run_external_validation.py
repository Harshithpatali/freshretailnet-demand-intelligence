"""Dispatch and wait for the GitHub Actions external validation workflow.

Requirements:
- GitHub CLI (gh) installed and authenticated.
- Access to this repository's GitHub Actions.
- R2_* credentials configured as repository Actions secrets.

Run from the repository root:
    python scripts/run_external_validation.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any

WORKFLOW = "freshretailnet-lt-validation.yml"
REPOSITORY = "Harshithpatali/freshretailnet-demand-intelligence"


def gh(args: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["gh", *args],
        check=True,
        text=True,
        capture_output=capture,
    )


def list_recent_runs(branch: str) -> list[dict[str, Any]]:
    result = gh(
        [
            "run", "list",
            "--repo", REPOSITORY,
            "--workflow", WORKFLOW,
            "--branch", branch,
            "--limit", "10",
            "--json", "databaseId,status,createdAt,headBranch,url",
        ],
        capture=True,
    )
    payload = json.loads(result.stdout)
    return payload if isinstance(payload, list) else []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", default="main", help="Branch to validate (default: main)")
    args = parser.parse_args()

    if not shutil.which("gh"):
        print("GitHub CLI 'gh' was not found. Install it and retry.", file=sys.stderr)
        return 2

    try:
        gh(["auth", "status"])
        started_at = datetime.now(timezone.utc)
        print(f"Dispatching {WORKFLOW} on {args.branch} ...", flush=True)
        gh(["workflow", "run", WORKFLOW, "--repo", REPOSITORY, "--ref", args.branch])

        run = None
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            for candidate in list_recent_runs(args.branch):
                created = datetime.fromisoformat(candidate["createdAt"].replace("Z", "+00:00"))
                if created >= started_at and candidate.get("headBranch") == args.branch:
                    run = candidate
                    break
            if run:
                break
            time.sleep(3)

        if not run:
            print(
                "The workflow was dispatched, but its run ID was not visible within 120 seconds. "
                "Check the Actions page.",
                file=sys.stderr,
            )
            return 3

        print(f"Workflow run: {run['url']}", flush=True)
        print("Waiting for completion ...", flush=True)
        gh([
            "run", "watch", str(run["databaseId"]),
            "--repo", REPOSITORY,
            "--exit-status",
            "--interval", "15",
        ])
        print("External validation workflow completed successfully.", flush=True)
        return 0
    except subprocess.CalledProcessError as exc:
        print(f"GitHub CLI command failed with exit code {exc.returncode}.", file=sys.stderr)
        return exc.returncode or 1
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        print(f"Could not parse GitHub Actions run metadata: {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
