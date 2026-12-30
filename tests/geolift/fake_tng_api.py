"""In-process HTTP fake of the TNG API surface used by ``scripts/data/acquire_tng_cohort.py``.

Serves the three endpoints the acquirer touches:

* ``GET /api/TNG50-1/``                       -> simulation metadata (authentication check)
* ``GET /api/TNG50-1/snapshots/99/subhalos/{id}/`` -> subhalo JSON (``snap``, ``len_STARS``, ``mass_stars``)
* ``GET /api/TNG50-1/snapshots/99/subhalos/{id}/cutout.hdf5?stars=...`` -> HDF5 cutout bytes

The cutouts mimic the real product: ``PartType4`` with float32 ``Coordinates``
(ckpc/h), float32 ``Masses`` (1e10 Msun/h, with stellar-evolution mass-loss
variation), float32 ``GFM_StellarFormationTime`` (scale factor; a fraction of
the entries is 0 = wind phase) and int64 ``ParticleIDs``. The subhalo JSON
``mass_stars`` is the sum over ALL PartType4 entries (wind phase included), as
in the TNG group catalogue, so the genuine-star mass is lower by the wind
fraction.

Failure injection: ``fail_status`` maps a subhalo id to an HTTP status for the
cutout request; ``inconsistent`` scales the cutout masses (catalogue mismatch).
"""
from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Optional

import numpy as np

H = 0.6774
BASE_MASS_1E10_PER_H = 8.5e-4  # ~1.25e6 Msun; a coarse fake resolution keeps tests fast


def genuine_mass_msun(subhalo_id: int, n: int, seed: int = 0, wind_fraction: float = 0.01) -> float:
    """Stellar mass of the genuine (SFT > 0) stars, in Msun (what the Atlas catalogue reports)."""
    x, m, sft, _ = galaxy_particles(subhalo_id, n, seed, wind_fraction)
    return float(m[sft > 0].astype(np.float64).sum() * 1e10 / H)


def make_catalogue(n: int, particles_per_galaxy: int = 4000, seed: int = 0, wind_fraction: float = 0.01) -> list:
    """Catalogue rows whose stellar masses match the served cutouts (mass-stratified by construction)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        sid = 1000 + 7 * i
        n_part = int(particles_per_galaxy * (1 + i) / (n + 1)) + 100  # rising mass with rank
        rows.append({"subhalo_id": sid, "stellar_mass": genuine_mass_msun(sid, n_part, seed, wind_fraction),
                     "half_mass_radius": float(rng.uniform(1.5, 8.0)), "n_particles": n_part})
    return rows


def galaxy_particles(subhalo_id: int, n: int, seed: int = 0, wind_fraction: float = 0.01,
                     mass_scale: float = 1.0):
    rng = np.random.default_rng(seed + subhalo_id)
    n_bulge = int(0.25 * n)
    r_b = rng.normal(0.0, 1.5, (n_bulge, 3))
    rd = rng.exponential(3.0, n - n_bulge)
    phi = rng.uniform(0, 2 * np.pi, n - n_bulge)
    disk = np.stack([rd * np.cos(phi), rd * np.sin(phi), rng.normal(0.0, 0.3, n - n_bulge)], axis=1)
    x = np.concatenate([r_b, disk]) * (1.0 + 0.4 * np.log10(max(subhalo_id, 10) / 1000.0))
    m = BASE_MASS_1E10_PER_H * rng.uniform(0.6, 1.0, n) * mass_scale
    sft = rng.uniform(0.05, 1.0, n)
    n_wind = int(wind_fraction * n)
    sft[:n_wind] = 0.0
    return x.astype(np.float32), m.astype(np.float32), sft.astype(np.float32), (np.arange(n, dtype=np.int64) + subhalo_id * 100000)


def write_fake_cutout_bytes(subhalo_id: int, n: int, seed: int = 0, wind_fraction: float = 0.01,
                            mass_scale: float = 1.0) -> bytes:
    import h5py

    x, m, sft, pid = galaxy_particles(subhalo_id, n, seed, wind_fraction, mass_scale)
    buf = io.BytesIO()
    with h5py.File(buf, "w") as fh:
        header = fh.create_group("Header")
        header.attrs["HubbleParam"] = H
        header.attrs["Time"] = 1.0
        header.attrs["Redshift"] = 0.0
        grp = fh.create_group("PartType4")
        grp.create_dataset("Coordinates", data=x)
        grp.create_dataset("Masses", data=m)
        grp.create_dataset("GFM_StellarFormationTime", data=sft)
        grp.create_dataset("ParticleIDs", data=pid)
    return buf.getvalue()


class FakeTNGAPI:
    def __init__(self, catalogue: list, particles_per_galaxy: int = 4000, seed: int = 0,
                 wind_fraction: float = 0.01, fail_status: Optional[Dict[int, int]] = None,
                 inconsistent: Optional[Dict[int, float]] = None):
        self.catalogue = catalogue
        self.particles_per_galaxy = particles_per_galaxy
        self.seed = seed
        self.wind_fraction = wind_fraction
        self.fail_status = dict(fail_status or {})
        self.inconsistent = dict(inconsistent or {})
        self.requests: list = []
        self._lock = threading.Lock()
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # silence
                pass

            def _send(self, status, body: bytes, content_type="application/json"):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                key = self.headers.get("api-key")
                path = self.path.split("?")[0]
                with api._lock:
                    api.requests.append((path, key))
                if path.startswith("/api/") and key != "fake-key-123":
                    return self._send(401, b'{"detail": "Invalid API key"}')
                if path == "/api/TNG50-1/":
                    return self._send(200, json.dumps({"name": "TNG50-1", "snapshots": [99]}).encode())
                if path == "/files/data/baes24_tng50_skirt_atlas.txt":
                    # the public Atlas catalogue format: comment header + id, M*, Mgas, Mdm, SFR, Rhalf
                    body = ["# TNG50-SKIRT Atlas (fake)", "# column 0: subhalo ID", "# column 1: stellar mass [Msun]"]
                    for row in api.catalogue:
                        body.append(f"{row['subhalo_id']} {row['stellar_mass']:.6e} 0 0 0 {row.get('half_mass_radius', 3.0):.4f}")
                    return self._send(200, ("\n".join(body) + "\n").encode(), "text/plain")
                if path.startswith("/api/TNG50-1/snapshots/99/subhalos/") and path.endswith("/cutout.hdf5"):
                    sid = int(path[: -len("/cutout.hdf5")].split("/")[-1])
                    if sid in api.fail_status:
                        return self._send(api.fail_status[sid], b'{"detail": "injected failure"}')
                    scale = api.inconsistent.get(sid, 1.0)
                    n_part = api._particles(sid)
                    body = write_fake_cutout_bytes(sid, n_part, api.seed, api.wind_fraction, scale)
                    return self._send(200, body, "application/octet-stream")
                if path.startswith("/api/TNG50-1/snapshots/99/subhalos/"):
                    sid = int(path.rstrip("/").split("/")[-1])
                    n_part = api._particles(sid)
                    x, m, sft, _ = galaxy_particles(sid, n_part, api.seed, api.wind_fraction,
                                                     api.inconsistent.get(sid, 1.0))
                    return self._send(200, json.dumps({"id": sid, "snap": 99, "len_STARS": int(len(m)),
                                                       "mass_stars": float(m.astype(np.float64).sum())}).encode())
                return self._send(404, b'{"detail": "not found"}')

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)

        self._server.daemon_threads = True
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def start(self) -> str:
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _particles(self, sid: int) -> int:
        for row in self.catalogue:
            if row["subhalo_id"] == sid and "n_particles" in row:
                return int(row["n_particles"])
        return int(self.particles_per_galaxy)
