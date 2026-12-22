"""One controlled diagnostic request against the TNG product endpoint (subhalo 208816).

Answers a single question: why did the atlas download return HTTP 403, when the
acquisition code is byte-identical to the version that acquired 24 galaxies?

Security: the API key is only ever read into a header. It is never printed,
hashed into output, or written to the report; redaction is applied to the body.
"""
from __future__ import annotations
import json, os, re, sys, time, urllib.error, urllib.request
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
from galfold.cohort import API, RUN, SNAPSHOT, product_url

SUBHALO = 208816
OUT = _REPO / "docs/evidence/r2_camera_audit/tng_endpoint_diagnostic.json"

def redact(text: str) -> str:
    text = re.sub(r"(api[_-]?key=)[^&\s\"']+", r"\1REDACTED", text, flags=re.I)
    key = os.environ.get("TNG_API_KEY", "")
    if key and len(key) > 6:
        text = text.replace(key, "REDACTED")
    return text[:800]

def request(url: str, with_key: bool, limit: int = 4096) -> dict:
    headers = {"api-key": os.environ.get("TNG_API_KEY", "")} if with_key else {}
    started = time.time()
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            payload = response.read(limit)
            return {"status": response.status, "duration_s": round(time.time() - started, 2),
                    "headers": {k: v for k, v in response.headers.items()
                                if k.lower() in ("content-length", "content-type", "retry-after",
                                                 "x-ratelimit-limit", "x-ratelimit-remaining",
                                                 "x-ratelimit-reset", "server", "date")},
                    "bytes": len(payload), "body": redact(payload.decode("utf-8", "replace")),
                    "url": redact(url)}
    except urllib.error.HTTPError as exc:
        body = exc.read(2048).decode("utf-8", "replace")
        return {"status": exc.code, "duration_s": round(time.time() - started, 2),
                "headers": {k: v for k, v in exc.headers.items()
                            if k.lower() in ("content-length", "content-type", "retry-after",
                                             "x-ratelimit-limit", "x-ratelimit-remaining",
                                             "x-ratelimit-reset", "server", "date")},
                "bytes": len(body), "body": redact(body), "url": redact(url)}
    except Exception as exc:  # noqa: BLE001
        return {"status": None, "error": type(exc).__name__, "detail": redact(str(exc)),
                "duration_s": round(time.time() - started, 2), "url": redact(url)}

def main() -> int:
    record: dict = {"schema": "galfold.r2_tng_endpoint_diagnostic/v1", "subhalo": SUBHALO,
                    "urls": {"api": API, "run": RUN, "snapshot": SNAPSHOT},
                    "api_key_present": bool(os.environ.get("TNG_API_KEY")),
                    "api_key_length_class": "empty" if not os.environ.get("TNG_API_KEY")
                                            else ("short" if len(os.environ["TNG_API_KEY"]) < 20 else "normal")}
    subhalo_url = f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{SUBHALO}/"
    meta = request(subhalo_url, with_key=True)
    record["subhalo_metadata"] = meta
    products = []
    try:
        payload = json.loads(meta.get("body", "")) if meta.get("status") == 200 else {}
        # collect any key that looks like a product listing
        products = [key for key in payload if any(token in key.lower() for token in ("skirt", "image", "product", "cutout"))]
        record["metadata_product_keys"] = {key: payload[key] for key in products if isinstance(payload[key], (str, list, dict))}
    except Exception as exc:  # noqa: BLE001
        record["metadata_parse_error"] = type(exc).__name__
    record["metadata_mentions_skirt"] = any("skirt" in key.lower() for key in products)
    record["product_url_used"] = redact(product_url(SUBHALO, "atlas"))
    # exactly one controlled acquisition attempt, concurrency 1
    attempt = request(product_url(SUBHALO, "atlas"), with_key=True, limit=2048)
    record["single_attempt"] = attempt

    status = attempt.get("status")
    body = (attempt.get("body") or "").lower()
    headers = {k.lower(): v for k, v in (attempt.get("headers") or {}).items()}
    if status == 200:
        verdict, why = "NONE", "the product endpoint answered 200 for this request"
    elif status == 401:
        verdict, why = "A", "401: the credential was rejected outright"
    elif status == 403 and ("retry-after" in headers or "throttl" in body or "rate" in body):
        verdict, why = "B", "403 carrying rate-limit/retry information"
    elif status == 403 and not record["metadata_mentions_skirt"]:
        verdict, why = "C", "403 and the API metadata lists no skirt product for this subhalo"
    elif status == 403:
        verdict, why = "B_or_C", "403 with no rate-limit signal, but metadata does mention a skirt product"
    else:
        verdict, why = "E", f"unexpected outcome (status={status})"
    record["verdict"] = verdict
    record["verdict_reason"] = why
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"verdict": verdict, "reason": why, "status": status,
                      "api_key_present": record["api_key_present"],
                      "metadata_mentions_skirt": record["metadata_mentions_skirt"],
                      "headers": attempt.get("headers")}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
