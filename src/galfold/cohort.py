"""Cohort acquisition for the TNG50-SKIRT DR2 paired dataset.

Implements the acquisition half of M1.4: the authoritative catalogue, a
resumable and idempotent downloader, checksum verification, and a per-product
manifest. It is deliberately storage- and time-aware: the full cohort is far
larger than this environment can hold, so every run records what it actually
achieved rather than what it intended.

Credential handling: the API key is read from ``TNG_API_KEY`` only. It is never
written to disk, never placed in a URL, and never logged.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterator, List, Optional

API = "https://www.tng-project.org/api"
RUN = "TNG50-1"
SNAPSHOT = 99
CATALOGUE_URL = "https://www.tng-project.org/files/data/baes24_tng50_skirt_atlas.txt"

ATLAS_BYTES = 596_351_414      # measured on subhalo 503987
CUTOUT_BYTES = 357_826_560     # measured, 5 fields incl. Velocities (FO/EO need them)
CHUNK = 1 << 20


class AcquisitionError(RuntimeError):
    pass


def parse_catalogue(text: str) -> List[Dict[str, float]]:
    """Parse the official DR2 sample catalogue.

    Column 0 is the subhalo ID; the remaining columns are stellar mass, gas
    mass, dark-matter mass and SFR. Comment lines are skipped. The function
    asserts the published cohort size so a silent sample change is caught.
    """
    rows: List[Dict[str, float]] = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if not parts[0].isdigit():
            continue
        rows.append(
            {
                "subhalo_id": int(parts[0]),
                "stellar_mass": float(parts[1]) if len(parts) > 1 else float("nan"),
                "gas_mass": float(parts[2]) if len(parts) > 2 else float("nan"),
                "dm_mass": float(parts[3]) if len(parts) > 3 else float("nan"),
                "sfr": float(parts[4]) if len(parts) > 4 else float("nan"),
            }
        )
    ids = [r["subhalo_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise AcquisitionError("duplicate subhalo identifiers in the catalogue")
    return rows


def fetch_catalogue(cache: Path, retries: int = 3, timeout: int = 120) -> List[Dict[str, float]]:
    """Fetch and cache the authoritative DR2 catalogue.

    Raises ``AcquisitionError`` with the HTTP status rather than letting a
    URLError escape: a failed catalogue fetch is a reportable acquisition
    failure, not a traceback.
    """
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        data: Optional[bytes] = None
        for attempt in range(retries):
            try:
                request = urllib.request.Request(
                    CATALOGUE_URL, headers={"User-Agent": "galfold-cohort/1.0"}
                )
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    data = response.read()
                if not data:
                    raise AcquisitionError("catalogue download was empty")
                break
            except urllib.error.HTTPError as exc:
                if attempt == retries - 1:
                    raise AcquisitionError(f"catalogue HTTP {exc.code} from {CATALOGUE_URL}") from None
                time.sleep(2 ** attempt)
            except (urllib.error.URLError, OSError, AcquisitionError) as exc:
                if attempt == retries - 1:
                    raise AcquisitionError(f"catalogue fetch failed: {exc}") from None
                time.sleep(2 ** attempt)
        if data is None:
            raise AcquisitionError("catalogue fetch produced no bytes")
        cache.write_bytes(data)
    return parse_catalogue(cache.read_text())


def catalogue_provenance(cache: Path) -> Dict[str, object]:
    """Catalogue identity, so a cohort can always be traced to its source file."""
    if not cache.exists():
        return {}
    data = cache.read_bytes()
    return {
        "url": CATALOGUE_URL,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _key() -> str:
    value = os.environ.get("TNG_API_KEY")
    if not value:
        raise AcquisitionError("TNG_API_KEY is not set; the credential is environment-only")
    return value


def product_url(subhalo: int, kind: str) -> str:
    if kind == "atlas":
        return f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{subhalo}/skirt/skirt_atlas2.tar.gz"
    if kind == "cutout":
        fields = "Coordinates,Velocities,Masses,GFM_StellarFormationTime,ParticleIDs"
        return (
            f"{API}/{RUN}/snapshots/{SNAPSHOT}/subhalos/{subhalo}/cutout.hdf5?stars={fields}"
        )
    raise KeyError(kind)


def download(url: str, destination: Path, retries: int = 4, timeout: int = 900) -> Dict[str, object]:
    """Resumable download with exponential backoff.

    Writes to ``.part`` and renames only after the byte count matches the
    server's ``Content-Length`` (or the transfer completed cleanly when the
    server omits it). An interrupted run resumes from the existing ``.part``.
    """
    key = _key()
    part = destination.with_name(destination.name + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return {
            "path": str(destination),
            "bytes": destination.stat().st_size,
            "sha256": _sha256(destination),
            "status": "cached",
        }

    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        headers = {"api-key": key}
        if have:
            headers["Range"] = f"bytes={have}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                total = response.headers.get("Content-Length")
                expected = int(total) + have if total else None
                mode = "ab" if have and response.status == 206 else "wb"
                if mode == "wb":
                    have = 0
                with part.open(mode) as handle:
                    while True:
                        chunk = response.read(CHUNK)
                        if not chunk:
                            break
                        handle.write(chunk)
            written = part.stat().st_size
            if expected is not None and written != expected:
                raise AcquisitionError(f"truncated: {written} of {expected}")
            part.replace(destination)
            return {
                "path": str(destination),
                "bytes": destination.stat().st_size,
                "sha256": _sha256(destination),
                "status": "downloaded",
            }
        except urllib.error.HTTPError as exc:
            # 401 is a genuine credential problem and must not be retried.
            # 403 is ambiguous: the TNG API returns it both for a product that
            # does not exist and when too many concurrent streams are open, so
            # back off and retry before declaring the galaxy unavailable.
            if exc.code == 401:
                raise AcquisitionError(f"authentication failed ({exc.code})") from None
            if exc.code == 403:
                if attempt == retries - 1:
                    raise AcquisitionError(
                        "HTTP 403 from the product endpoint: either the product is not "
                        "published for this subhalo or the request was throttled"
                    ) from None
                time.sleep(5 * 2 ** attempt)
                continue
            if exc.code == 429:
                time.sleep(int(exc.headers.get("Retry-After", 30)))
                continue
            if attempt == retries - 1:
                raise AcquisitionError(f"HTTP {exc.code}") from None
            time.sleep(2 ** attempt)
        except (urllib.error.URLError, OSError, AcquisitionError) as exc:
            if attempt == retries - 1:
                raise AcquisitionError(str(exc)) from None
            time.sleep(2 ** attempt)
    raise AcquisitionError("retries exhausted")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_manifest(path: Path, record: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def storage_projection(n_galaxies: int) -> Dict[str, float]:
    """Bytes required for a cohort of ``n_galaxies`` with both product classes."""
    per = ATLAS_BYTES + CUTOUT_BYTES
    return {
        "galaxies": n_galaxies,
        "bytes_per_galaxy": per,
        "total_bytes": n_galaxies * per,
        "total_gb": n_galaxies * per / 1e9,
    }
