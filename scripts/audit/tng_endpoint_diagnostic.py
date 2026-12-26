"""One controlled TNG product request (subhalo 208816), structured allowlisted evidence.

The earlier run lost its evidence because the literal header *label* "api-key"
appeared in response metadata and tripped the credential scanner. This script
therefore records a fixed allowlist of fields only: status, duration, bytes, safe
headers, a short excerpt, the metadata availability result and a category.

Sanitisation order: exact secret values are removed first, then the header label
is normalised. The secret scanner is not weakened - the final record is checked
for the secret and the process fails non-zero if any trace remains.
"""
from __future__ import annotations
import json, os, re, sys, time, urllib.error, urllib.request
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
from galfold.cohort import API, RUN, SNAPSHOT, product_url

SUBHALO = 208816
OUT = _REPO / "docs/evidence/r2_camera_audit/tng_endpoint_diagnostic.json"
SAFE_HEADERS = ("content-type", "content-length", "retry-after", "x-ratelimit-limit",
                "x-ratelimit-remaining", "x-ratelimit-reset", "x-request-id", "via", "date")


def sanitise(text: str) -> str:
    """Remove the secret first, then normalise the header label."""
    secret = os.environ.get("TNG_API_KEY", "")
    if secret and len(secret) > 6:
        text = text.replace(secret, "<redacted-secret>")
    text = re.sub(r"api[\-_ ]?key", "API_KEY_HEADER", text, flags=re.I)
    return text


def safe_headers(headers) -> dict:
    out = {}
    for name, value in headers.items():
        if name.lower() in SAFE_HEADERS:
            out[name.lower()] = sanitise(str(value))[:120]
    return out


def attempt(url: str, with_key: bool, limit: int = 2048) -> dict:
    headers = {"api-key": os.environ.get("TNG_API_KEY", "")} if with_key else {}
    started = time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
            payload = response.read(limit)
            return {"status_code": int(response.status), "duration_s": round(time.time() - started, 2),
                    "bytes_read": len(payload), "safe_headers": safe_headers(response.headers),
                    "body_excerpt": sanitise(payload.decode("utf-8", "replace"))[:400]}
    except urllib.error.HTTPError as exc:
        body = exc.read(2048).decode("utf-8", "replace")
        return {"status_code": int(exc.code), "duration_s": round(time.time() - started, 2),
                "bytes_read": len(body), "safe_headers": safe_headers(exc.headers),
                "body_excerpt": sanitise(body)[:400]}
    except Exception as exc:  # noqa: BLE001
        return {"status_code": None, "duration_s": round(time.time() - started, 2), "bytes_read": 0,
                "safe_headers": {}, "body_excerpt": "", "transport_error": type(exc).__name__}


def categorise(result: dict, metadata: dict) -> tuple[str, str]:
    """Classify from evidence only.

    A 403 on the *metadata* call is not evidence that a product is absent: it
    only means the metadata could not be read. Absence is claimed solely when
    the metadata was actually retrieved and lists no skirt product.
    """
    status = result.get("status_code")
    body = (result.get("body_excerpt") or "").lower()
    headers = result.get("safe_headers") or {}
    ctype = (headers.get("content-type") or "").lower()
    metadata_readable = metadata.get("metadata_status") == 200 and metadata.get("metadata_mentions_skirt") is not None
    mentions_skirt = bool(metadata.get("metadata_mentions_skirt"))
    auth_signal = any(token in body for token in ("no valid user", "invalid", "authentication", "unauthor"))
    if status == 200 and ("gzip" in ctype or "octet-stream" in ctype or result.get("bytes_read")):
        return "OK_ARCHIVE_AVAILABLE", "product endpoint answered 200 and served archive bytes"
    if status == 429 or "retry-after" in headers:
        return "B_RATE_LIMIT", "explicit rate-limit signal"
    if status in (401, 403) and auth_signal:
        return "A_AUTH_FAILURE", f"HTTP {status} with a credential-rejection message in the body"
    if status == 403 and metadata_readable and not mentions_skirt:
        return "C_PRODUCT_UNAVAILABLE", "403 and readable metadata lists no skirt product"
    if status in (404, 400, 405):
        return "D_ENDPOINT_DEFECT", f"HTTP {status} indicates a wrong URL or method"
    return "E_INCONCLUSIVE", f"unexpected outcome (status={status}, transport={result.get('transport_error')})"


def main() -> int:
    secret = os.environ.get("TNG_API_KEY", "")
    record: dict = {
        "schema": "galfold.r2_tng_endpoint_diagnostic/v2",
        "subhalo": SUBHALO,
        "concurrency": 1,
        "header_label_used": "API_KEY_HEADER",
        "credential_present": bool(secret),
        "credential_length_class": "empty" if not secret else ("short" if len(secret) < 20 else "normal"),
    }
    subhalo_url = f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{SUBHALO}/"
    meta_raw = attempt(subhalo_url, with_key=True)
    metadata: dict = {"metadata_status": meta_raw.get("status_code"),
                      "metadata_bytes": meta_raw.get("bytes_read")}
    product_keys: list[str] = []
    try:
        payload = json.loads(meta_raw.get("body_excerpt", "") or "{}")
        product_keys = sorted(k for k in payload
                              if any(t in k.lower() for t in ("skirt", "product", "image", "cutout")))
        metadata["metadata_mentions_skirt"] = any("skirt" in k.lower() for k in payload)
    except Exception as exc:  # noqa: BLE001
        metadata["metadata_mentions_skirt"] = None
        metadata["metadata_parse_error"] = type(exc).__name__
    metadata["product_like_keys"] = product_keys[:12]
    record["product_metadata"] = metadata
    record["product_metadata_status"] = (
        "listed" if metadata.get("metadata_mentions_skirt")
        else ("readable_but_not_listed" if metadata.get("metadata_status") == 200
              else "unreadable_do_not_infer_absence"))

    # Exactly one controlled product request.
    result = attempt(product_url(SUBHALO, "atlas"), with_key=True)
    record["single_attempt"] = result
    category, reason = categorise(result, metadata)
    record["category"] = category
    record["category_reason"] = reason

    blob = json.dumps(record)
    if secret and len(secret) > 6 and secret in blob:
        print("::error::secret survived sanitisation; refusing to write evidence", file=sys.stderr)
        return 3
    record["secret_absent_from_record"] = True
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"category": category, "reason": reason,
                      "status_code": result.get("status_code"),
                      "duration_s": result.get("duration_s"),
                      "bytes_read": result.get("bytes_read"),
                      "safe_headers": result.get("safe_headers"),
                      "metadata_status": metadata.get("metadata_status"),
                      "metadata_mentions_skirt": metadata.get("metadata_mentions_skirt")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
