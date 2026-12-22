"""Emit the R2 camera contract (JSON) and the Phase 3 audit report (Markdown).

Generated from :mod:`galfold.camera_contract` so the report and the code cannot
drift apart. Run: ``python scripts/audit/write_camera_contract.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

from galfold import camera_contract as cc  # noqa: E402

#: How each unresolved property could be closed, and by what evidence.
RESOLUTION_PLAN = {
    "image_axis_order": (
        "Correlate O1-O4 optical images with PartType4 mass projections computed along the "
        "documented LOS on a multi-galaxy calibration subset; the axis mapping that is consistent "
        "across galaxies (and beats the other orderings) fixes the order. Diagnostic only: it "
        "cannot by itself prove camera correctness."
    ),
    "roll": (
        "The same calibration sweep over in-plane rotation, held fixed across all calibration "
        "galaxies and then checked on held-out galaxies. A per-galaxy best-fit roll would be a "
        "leak, so the audit must report one global value plus its residual spread."
    ),
    "parity_handedness": (
        "Requires an asymmetric feature: compare the dust-attenuated image with the matching "
        "dust-free image and the mass projection. Handedness is only identifiable if the "
        "morphology is asymmetric; otherwise it stays unresolved and must be reported as such."
    ),
    "line_of_sight_sign": (
        "NOT resolvable from an integrated mass projection, which is symmetric under LOS reversal. "
        "The dust-attenuated versus dust-free pair is the candidate discriminator (near-side dust "
        "attenuates differently from far-side dust). Until that is measured, depth sign remains a "
        "gauge choice."
    ),
    "galaxy_centering": (
        "Measure the FITS image centroid (and the peak of the SDSS r band) against the PartType4 "
        "mass centroid in the same frame; report the offset distribution rather than assuming zero."
    ),
}

STATUS_ORDER = {"documented": 0, "derived": 1, "unresolved": 2}


def build_report(payload: dict) -> str:
    imaging = payload["imaging"]
    lines = [
        "# R2 Phase 3 - O1-O4 camera and coordinate audit",
        "",
        f"**Verdict: {payload['verdict']}** - `geometry_verified = {str(payload['geometry_verified']).lower()}`.",
        "",
        "The published convention fixes *where the observer sits* for O1-O5 in simulation "
        "coordinates. It does not fix how the delivered FITS plane is laid out, so the projection "
        "loss stays disabled and R2 is **not** cleared for cohort acquisition on geometry grounds.",
        "",
        "## Sources inspected",
        "",
        f"- observer directions: {payload['sources']['observer_angles']}",
        f"- field of view / sampling: {payload['sources']['scale_and_dr2_settings']}",
        f"- repository contract: `{payload['sources']['repo_contract']}`",
        "- ingestion code: `src/galfold/dr2.py` (FO/EO only), `src/galfold/dr2_r2.py` (O1-O4 selection)",
        "- model lifting: `src/galfold/r2_om3d.py` (`fov` treated as a half-extent)",
        "",
        "## Resolved properties",
        "",
        "| property | status | source | value |",
        "| --- | --- | --- | --- |",
    ]
    for name, meta in sorted(payload["properties"].items(), key=lambda item: STATUS_ORDER[item[1]["status"]]):
        if meta["status"] == "unresolved":
            continue
        lines.append(f"| {name} | {meta['status']} | {meta['source']} | {meta['detail']} |")
    lines += [
        "",
        "Published observer positions (theta from +z, phi from +x toward +y, simulation frame):",
        "",
        "| view | theta [deg] | phi [deg] | LOS unit vector (sim frame) | det(basis) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for view, data in payload["views"].items():
        los = ", ".join(f"{value:+.4f}" for value in data["geometric_los_unit_vector_sim_frame"])
        lines.append(
            f"| {view} | {data['theta_deg']:.6f} | {data['phi_deg']:.6f} | ({los}) | "
            f"{data['camera_basis_det']:+.3f} |"
        )
    control = payload["control_view"]
    lines += [
        "",
        f"Control view: **{control['name']}** is {control['relation']} to O4, deviation "
        f"{control['antipodal_deviation_deg']:.2e} deg. This is an arithmetic check of the published "
        "table, and is the strongest independent consistency evidence available without FITS data.",
        "",
        "## Imaging geometry",
        "",
        f"- field of view: {imaging['fov_full_kpc']:.0f} kpc **full extent** (half-extent "
        f"{imaging['fov_half_kpc']:.0f} kpc) per the DR2 documentation",
        f"- pixel scale: {imaging['pixel_scale_pc']:.0f} pc, i.e. {imaging['n_pixels_dr2']} pixels across",
        f"- semantics caveat: {imaging['fov_semantics']}",
        f"- units: {imaging['bunit']}",
        "",
        "## Unresolved properties",
        "",
        "| property | what is missing | how it can be closed |",
        "| --- | --- | --- |",
    ]
    for name in payload["unresolved"]:
        meta = payload["properties"][name]
        lines.append(f"| {name} | {meta['detail']} | {RESOLUTION_PLAN.get(name, 'no plan recorded')} |")
    lines += [
        "",
        "## Consequences",
        "",
        "Blocked while the table above has entries:",
        "",
    ]
    lines += [f"- {item}" for item in payload["blocked_operations"]]
    lines += [
        "",
        "Shape and total-mass terms remain trainable; they do not assume any image layout. The "
        "matched-camera projection loss may not be used, and no predicted volume may be described "
        "as correctly oriented in simulation coordinates.",
        "",
        "## What was and was not done",
        "",
        "Done: documented directions encoded with citations; O5-antipodal arithmetic verified; "
        "field of view, pixel scale and fov semantics reconciled; orthonormality and determinant "
        "checked for every view; every layout property explicitly marked unresolved.",
        "",
        "Not done, and not claimed: no FITS header was inspected in this phase, no optical image was "
        "compared with a mass projection, no roll/parity/LOS/centering was measured, and no "
        "calibration subset was fitted. Those require the real O1-O4 members and belong to the "
        "empirical half of the audit, which must run before acquisition is declared safe.",
        "",
        "## Why not PASS",
        "",
        "A PASS would require every property in the table to have either a source or an independent "
        "empirical validation. Four of the nine properties have neither, and they are exactly the "
        "ones a projection loss depends on. Passing software tests does not change that, so the "
        "verdict is PARTIAL and `geometry_verified` stays false.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    payload = cc.contract()
    evidence = _REPO / "docs/evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "r2_camera_contract.json").write_text(json.dumps(payload, indent=2) + "\n")
    (evidence / "r2_camera_audit.md").write_text(build_report(payload))
    print(f"verdict={payload['verdict']} geometry_verified={payload['geometry_verified']}")
    print(f"unresolved={payload['unresolved']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
