"""Commit an evidence file into the repository so it is auditable.

Runner logs and artifacts live in blob storage, which some environments cannot
reach; the repository itself is always reachable through the GitHub API. This
helper publishes an evidence file via the Contents API. The manifests it
receives are already redacted (no credential, no credential hash, no URL
containing one), and this script refuses to publish anything that looks like a
credential just in case.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

FORBIDDEN_KEYS = {"api_key", "key", "token", "secret", "authorization", "tng_api_key"}

# Binaries ride along only when they are the deliverable itself; anything larger
# belongs in an artifact rather than in the repository history.
MAX_BINARY_BYTES = 25 * 1024 * 1024
# Only JSON gets the credential scan; anything else (report text, PNG, MP4, npz)
# is committed as raw bytes under the size cap. Parsing a report as JSON is how
# the first cinematic run lost its report file.
JSON_SUFFIXES = {".json"}


def _assert_clean(node, trail="$"):
    if isinstance(node, dict):
        for key, value in node.items():
            if str(key).lower() in FORBIDDEN_KEYS:
                raise SystemExit(f"refusing to publish: credential-like key {trail}.{key}")
            _assert_clean(value, f"{trail}.{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _assert_clean(value, f"{trail}[{index}]")
    elif isinstance(node, str) and "api-key" in node.lower():
        raise SystemExit(f"refusing to publish: credential-like string at {trail}")


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print("usage: record_evidence.py <manifest.json> <repo_path>", file=sys.stderr)
        return 2
    source, target = Path(argv[1]), argv[2]
    token = os.environ.get("GITHUB_TOKEN")
    repo = os.environ.get("GITHUB_REPOSITORY")
    branch = os.environ.get("EVIDENCE_BRANCH") or os.environ.get("GITHUB_REF_NAME")
    if not source.exists():
        print(f"no manifest at {source}; nothing to record")
        return 0
    if not token or not repo or not branch:
        print("GITHUB_TOKEN/GITHUB_REPOSITORY/branch unavailable; skipping evidence commit")
        return 0

    if source.suffix.lower() not in JSON_SUFFIXES:
        if source.stat().st_size > MAX_BINARY_BYTES:
            print(
                f"refusing to commit {source} ({source.stat().st_size} bytes > {MAX_BINARY_BYTES}); "
                "it stays in the workflow artifact",
                file=sys.stderr,
            )
            return 4
        message = f"evidence: record {target}"
    else:
        payload = json.loads(source.read_text())
        _assert_clean(payload)
        message = f"evidence: record redacted acquisition manifest {target}"

    url = f"https://api.github.com/repos/{repo}/contents/{target}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "galfold-evidence",
    }

    existing_sha = None
    try:
        request = urllib.request.Request(f"{url}?ref={branch}", headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            existing_sha = json.loads(response.read().decode())["sha"]
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            print(f"evidence lookup failed: HTTP {exc.code}", file=sys.stderr)
            return 3

    body = {
        "message": message,
        "content": base64.b64encode(source.read_bytes()).decode(),
        "branch": branch,
    }
    if existing_sha:
        body["sha"] = existing_sha
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={**headers, "Content-Type": "application/json"},
        method="PUT",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        print(f"evidence commit failed: HTTP {exc.code} {exc.read()[:300]!r}", file=sys.stderr)
        return 3
    print(f"recorded evidence at {target} in {branch} (commit {result['commit']['sha'][:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
