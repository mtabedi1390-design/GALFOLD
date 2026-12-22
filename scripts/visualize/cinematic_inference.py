"""Load the trained GCBP-U checkpoint and render its reconstructed stellar-mass volume.

Three jobs, in order of importance:

1. Prove the exact artifact loads: SHA-256 is verified before any tensor is
   touched, ``load_state_dict(..., strict=True)`` is enforced, and any key
   mismatch is reported rather than ignored.
2. Run real inference on the held-out test galaxies, reproducing the held-out
   evaluation through the *training* script's own tensorisation and evaluator so
   the numbers are comparable to the training record by construction, plus
   volumetric comparisons against the PartType4 reference and a shuffled-input
   control.
3. Ray-march the predicted 32x32x32 mass volume into a cinematic orbit. The
   render source is the model's mass volume. SKIRT intensity is never rendered
   as though it were reconstructed mass.

Display trilinear interpolation smooths the *picture* only; the scientific data
stays at 32^3 and every metric is computed on the raw grid.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))

from galfold.gcbpu import (  # noqa: E402
    GCBPUConfig,
    GCBPUModel,
    project_mass,
    split_uncertainty,
)

# A false-colour transfer function: cool indigo shadow, magenta body, warm gold
# core. Legibility, not photometry -- documented in the render metadata.
_COLOUR_STOPS = [
    (0.00, (0.02, 0.02, 0.06)),
    (0.25, (0.16, 0.03, 0.34)),
    (0.50, (0.62, 0.10, 0.55)),
    (0.75, (1.00, 0.42, 0.30)),
    (1.00, (1.00, 0.93, 0.80)),
]


def _build_lut(size: int = 512) -> torch.Tensor:
    stops = _COLOUR_STOPS
    xs = torch.linspace(0.0, 1.0, size)
    lut = torch.zeros(size, 3)
    for (x0, c0), (x1, c1) in zip(stops[:-1], stops[1:]):
        mask = (xs >= x0) & (xs <= x1)
        t = ((xs[mask] - x0) / max(x1 - x0, 1e-9)).unsqueeze(-1)
        c0 = torch.tensor(c0)
        c1 = torch.tensor(c1)
        lut[mask] = c0 + t * (c1 - c0)
    return lut


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_trainer():
    """Import scripts/train/pilot_dr2.py so inference uses the training contracts."""
    spec = importlib.util.spec_from_file_location("pilot_dr2", _REPO / "scripts/train/pilot_dr2.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_checkpoint(path: Path, expected_sha256: Optional[str]) -> Tuple[GCBPUModel, GCBPUConfig, Dict]:
    if not path.is_file():
        raise SystemExit(f"checkpoint not found: {path}")
    actual = _sha256(path)
    if expected_sha256 and actual.lower() != expected_sha256.lower():
        raise SystemExit(
            f"checkpoint SHA-256 mismatch\n  expected {expected_sha256}\n  actual   {actual}"
        )
    # This file is our own artifact and carries numpy RNG state, which
    # weights_only=True cannot unpickle.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = GCBPUConfig(**checkpoint["config"]).validate()
    model = GCBPUModel(config)
    state = checkpoint["model"]
    try:
        incompatible = model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        missing = getattr(error, "missing_keys", None)
        unexpected = getattr(error, "unexpected_keys", None)
        raise SystemExit(
            "strict state_dict load failed (refusing to continue with a partial model)\n"
            f"  missing keys:   {missing}\n  unexpected keys: {unexpected}\n  original: {error}"
        ) from error
    model.eval()
    return model, config, checkpoint


# --------------------------------------------------------------------------- #
# volumetric rendering (display only; the science grid stays 32^3)
# --------------------------------------------------------------------------- #
def _trilinear(volume: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Trilinear sample a (D,H,W) volume at normalised coords in [-1, 1]^3.

    Display interpolation only. Every scientific number in this script is taken
    from the raw 32^3 voxels; this exists so the *picture* is smooth.
    """
    dims = torch.tensor(volume.shape, dtype=torch.float32)
    strides = torch.tensor([volume.shape[1] * volume.shape[2], volume.shape[2], 1])
    grid = (coords.clamp(-1.0, 1.0) + 1.0) * 0.5 * (dims - 1.0)
    base = grid.floor().clamp_min(0).clamp_max(dims - 2)
    frac = grid - base
    idx = base.long()
    flat = volume.reshape(-1)
    linear = idx[..., 0] * strides[0] + idx[..., 1] * strides[1] + idx[..., 2]
    accum = torch.zeros(coords.shape[:-1])
    for shift, weight in (
        (0, (1 - frac[..., 0]) * (1 - frac[..., 1]) * (1 - frac[..., 2])),
        (strides[0], frac[..., 0] * (1 - frac[..., 1]) * (1 - frac[..., 2])),
        (strides[1], (1 - frac[..., 0]) * frac[..., 1] * (1 - frac[..., 2])),
        (strides[0] + strides[1], frac[..., 0] * frac[..., 1] * (1 - frac[..., 2])),
        (strides[2], (1 - frac[..., 0]) * (1 - frac[..., 1]) * frac[..., 2]),
        (strides[0] + strides[2], frac[..., 0] * (1 - frac[..., 1]) * frac[..., 2]),
        (strides[1] + strides[2], (1 - frac[..., 0]) * frac[..., 1] * frac[..., 2]),
        (strides[0] + strides[1] + strides[2], frac[..., 0] * frac[..., 1] * frac[..., 2]),
    ):
        accum = accum + flat[linear + int(shift)] * weight
    return accum


def _background(height: int, width: int) -> torch.Tensor:
    """A dark, minimal sky: soft central lift, strong vignette, no invented stars."""
    yy = torch.linspace(-1, 1, height).unsqueeze(1)
    xx = torch.linspace(-1, 1, width).unsqueeze(0)
    radius = (xx ** 2 + yy ** 2).clamp(0, 2)
    lift = torch.exp(-radius * 1.6).unsqueeze(-1)
    near = torch.tensor([0.012, 0.014, 0.028])
    far = torch.tensor([0.003, 0.003, 0.008])
    return far + (near - far) * lift


def _blur_2d(image: torch.Tensor, sigma: float = 7.0) -> torch.Tensor:
    radius = int(3 * sigma)
    xs = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (xs / sigma) ** 2)
    kernel = kernel / kernel.sum()
    data = image.permute(2, 0, 1).unsqueeze(0)          # (1,3,H,W)
    data = F.conv2d(data, kernel.view(1, 1, 1, -1).repeat(3, 1, 1, 1), padding=(0, radius), groups=3)
    data = F.conv2d(data, kernel.view(1, 1, -1, 1).repeat(3, 1, 1, 1), padding=(radius, 0), groups=3)
    return data.squeeze(0).permute(1, 2, 0)


def _mass_extent(density_field: torch.Tensor, centroid_voxels: torch.Tensor) -> float:
    """Radius, in normalised units, containing 90% of the mass.

    Framing is derived from the volume rather than fixed, so a compact galaxy and
    an extended one are both framed sensibly without hand tuning.
    """
    weights = density_field.reshape(-1)
    axis = torch.arange(density_field.shape[0], dtype=torch.float32)
    grids = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)
    radii = ((grids - centroid_voxels) ** 2).sum(-1).sqrt()
    order = torch.argsort(radii)
    cumulative = torch.cumsum(weights[order], dim=0)
    cumulative = cumulative / cumulative[-1].clamp_min(1e-30)
    index = int(torch.searchsorted(cumulative, torch.tensor(0.9)).clamp_max(len(radii) - 1))
    radius_voxels = float(radii[order][index])
    return radius_voxels / max((density_field.shape[0] - 1) * 0.5, 1e-6)


def render_frame(volume: torch.Tensor, azimuth: float, elevation: float, width: int, height: int,
                 steps: int = 48, frame_scale: float = 1.0, gain: float = 4.5, gamma: float = 1.9,
                 depth_cue: float = 0.5, exposure: float = 5.0,
                 lut: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Emission-absorption ray march of the predicted mass volume.

    Appearance parameters were tuned on the predicted volumes themselves; they
    change the *picture* only. Nothing here alters the underlying voxels.
    """
    lut = _build_lut() if lut is None else lut
    peak = float(volume.max())
    if peak <= 0:
        raise SystemExit("predicted volume has no positive mass; refusing to render an empty field")
    density_field = (volume / peak).clamp_min(0.0).pow(gamma)

    az, el = math.radians(azimuth), math.radians(elevation)
    forward = torch.tensor([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    right = torch.cross(torch.tensor([0.0, 0.0, 1.0]), forward, dim=0)
    right = right / right.norm()
    up = torch.cross(forward, right, dim=0)

    # Framing follows the mass, not the cube: the decoder does not guarantee a
    # centred galaxy. This is a display transform; the voxels and every metric
    # stay in the original grid coordinates.
    weights = density_field.reshape(-1)
    axis = torch.arange(density_field.shape[0], dtype=torch.float32)
    grids = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1).reshape(-1, 3)
    centroid_voxels = (weights.unsqueeze(-1) * grids).sum(0) / weights.sum().clamp_min(1e-30)
    centroid = (centroid_voxels / (density_field.shape[0] - 1)) * 2.0 - 1.0

    # Auto-framing: the ray plane spans to contain the 90%-mass radius, scaled by
    # the shot's pull-back. Display geometry only.
    extent = _mass_extent(density_field, centroid_voxels)
    span = max(2.6 * extent * frame_scale, 0.12)
    us = torch.linspace(-span, span, width)
    vs = torch.linspace(span, -span, height)             # image rows run top-down
    plane = (
        right.view(1, 1, 3) * us.view(1, -1, 1)
        + up.view(1, 1, 3) * vs.view(-1, 1, 1)
    ).reshape(-1, 3)

    step = 2.0 / steps
    colour = torch.zeros(plane.shape[0], 3)
    opacity = torch.zeros(plane.shape[0])
    # Depth-chunked: one trilinear call covers several steps, so the 8-corner
    # gathers dominate instead of per-step Python overhead.
    chunk = 8
    with torch.no_grad():
        for start in range(0, steps, chunk):
            depths = torch.tensor([-1.0 + (index + 0.5) * step for index in range(start, min(start + chunk, steps))])
            coords = plane.unsqueeze(0) + forward.view(1, 1, 3) * depths.view(-1, 1, 1) - centroid.view(1, 1, 3)
            samples = _trilinear(density_field, coords).clamp_min(0.0)
            for offset in range(samples.shape[0]):
                sample = samples[offset]
                alpha = 1.0 - torch.exp(-sample * gain * step)
                rgb = lut[(sample.clamp(0, 1) * (lut.shape[0] - 1)).long()]
                transmission = 1.0 - opacity
                # Distant material sits deeper in the haze: a depth cue, not physics.
                depth = depths[offset].item()
                colour += (transmission * alpha).unsqueeze(-1) * rgb * (1.0 - depth_cue * (0.5 + 0.5 * depth))
                opacity += transmission * alpha

    emission = colour.reshape(height, width, 3)
    alpha_map = opacity.reshape(height, width)
    # Filmic roll-off keeps the core from clipping while the halo stays visible.
    toned = 1.0 - torch.exp(-exposure * emission)
    glow = _blur_2d(toned, sigma=max(width / 150.0, 3.0))
    sky = _background(height, width)
    frame = sky * (1.0 - alpha_map).unsqueeze(-1) + toned + 0.55 * glow
    return frame.clamp(0.0, 1.0)


def _font(size: int) -> ImageFont.FreeTypeFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def _overlay(frame: Image.Image, lines: List[Tuple[str, int, tuple]], title_alpha: float) -> Image.Image:
    draw = ImageDraw.Draw(frame, "RGBA")
    width, height = frame.size
    for text, size, position in lines:
        font = _font(size)
        x, y = position
        alpha = int(230 * title_alpha)
        if text == "GALFOLD":
            draw.text((x, y), text, font=font, fill=(255, 255, 255, alpha))
        else:
            draw.text((x, y), text, font=font, fill=(215, 222, 240, int(alpha * 0.75)))
    return frame


def _encode_video(frame_paths: List[Path], output: Path, fps: int) -> Optional[str]:
    """Encode with ffmpeg; returns None on success or a message describing the fallback."""
    candidates = []
    local = shutil.which("ffmpeg")
    if local:
        candidates.append([local])
    try:  # imageio-ffmpeg ships a static binary, so the render survives a bare runner
        import imageio_ffmpeg

        candidates.append([imageio_ffmpeg.get_ffmpeg_exe()])
    except Exception:  # noqa: BLE001
        pass
    pattern = str(frame_paths[0].parent / "frame_%04d.png")
    for command in candidates:
        result = subprocess.run(
            command + ["-y", "-framerate", str(fps), "-i", pattern, "-c:v", "libx264",
                       "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", str(output)],
            capture_output=True, text=True,
        )
        if result.returncode == 0 and output.is_file() and output.stat().st_size > 0:
            return None
        print(f"ffmpeg attempt failed: {result.stderr.strip().splitlines()[-1][:300] if result.stderr else 'no stderr'}")
    return "no working ffmpeg encoder; frames written as PNG sequence instead of MP4"


# --------------------------------------------------------------------------- #
# comparison figure
# --------------------------------------------------------------------------- #
def _panel(array: np.ndarray, size: int, scale: Optional[float] = None) -> Image.Image:
    data = array.astype(np.float32)
    if scale is None:
        scale = float(np.percentile(data, 99.5)) if data.max() > 0 else 1.0
    if scale <= 0:
        scale = 1.0
    normalised = np.clip(data / scale, 0.0, 1.0) ** 0.65
    return Image.fromarray((normalised * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)


def _rgb_composite(images: np.ndarray, band_mask: np.ndarray, view: int) -> np.ndarray:
    """Map SDSS g, r, i (fixed order 1,2,3) to an RGB preview of the *input*, for morphology only."""
    cube = images[view]
    rgb = np.stack([cube[3], cube[2], cube[1]], axis=-1) if cube.shape[0] > 3 else np.repeat(cube[[0]], 3, axis=-1)
    present = float(band_mask[view].mean())
    return rgb * present


def comparison_figure(galaxies: Dict[str, Dict], volumes: Dict[str, np.ndarray],
                      predictions: Dict[str, Dict], output: Path, width: int = 2200) -> None:
    ids = list(predictions)
    cell = 250
    header = 64
    label_h = 30
    columns = ["input FO (g,r,i)", "input EO (g,r,i)", "predicted MIP xy", "predicted MIP xz",
               "reference 3D MIP xy", "reference projection FO", "reference projection EO"]
    canvas_w = max(width, cell * len(columns) + 40)
    canvas_h = header + len(ids) * (cell + label_h + 18) + 20
    canvas = Image.new("RGB", (canvas_w, canvas_h), (8, 9, 16))
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 18), "GALFOLD · predicted stellar-mass volume vs PartType4 reference",
              font=_font(26), fill=(240, 240, 250))
    for column, name in enumerate(columns):
        draw.text((20 + column * cell, header - 4), name, font=_font(15), fill=(150, 160, 190))

    for row, sid in enumerate(ids):
        example = galaxies[sid]
        predicted = volumes[sid]
        reference = example["volume"]
        y = header + row * (cell + label_h + 18) + 18
        images = example["images"]
        mask = example["band_mask"]
        views = images.shape[0]
        panels = [
            _panel(_rgb_composite(images, mask, 0), cell),
            _panel(_rgb_composite(images, mask, min(1, views - 1)), cell),
            _panel(predicted.max(axis=0), cell),
            _panel(predicted.max(axis=1), cell),
            _panel(reference.max(axis=0), cell),
            _panel(example["mass_proj"][0], cell),
            _panel(example["mass_proj"][min(1, views - 1)], cell),
        ]
        for column, panel in enumerate(panels):
            canvas.paste(panel, (20 + column * cell, y))
        error = predictions[sid]["signed_log10_mass_error"]
        caption = (f"subhalo {sid} · predicted {predictions[sid]['predicted_mass_code']:.3f} vs reference "
                   f"{predictions[sid]['reference_mass_code']:.3f} M* (code units) · signed error {error:+.2f} dex")
        draw.text((22, y + cell + 6), caption, font=_font(16), fill=(200, 208, 232))
    canvas.save(output)


def still_frame(volume: torch.Tensor, output: Path, size: Tuple[int, int], steps: int, metadata: List[str]) -> None:
    frame = render_frame(volume, azimuth=38.0, elevation=24.0, width=size[0] // 2, height=size[1] // 2,
                         steps=steps, frame_scale=1.15)
    image = Image.fromarray((frame.numpy() * 255).astype(np.uint8)).resize(size, Image.LANCZOS)
    lines = [("GALFOLD", int(size[1] * 0.030), (int(size[0] * 0.045), int(size[1] * 0.055)))]
    for index, text in enumerate(metadata):
        lines.append((text, int(size[1] * 0.0135), (int(size[0] * 0.045), int(size[1] * (0.055 + 0.032 + index * 0.022)))))
    _overlay(image, lines, 1.0).save(output)


# --------------------------------------------------------------------------- #
# science
# --------------------------------------------------------------------------- #
def _safe_mean(values: List[Optional[float]]) -> Optional[float]:
    """Mean of whatever is measurable; None when the projection carried no contrast."""
    usable = [value for value in values if value is not None]
    return float(np.mean(usable)) if usable else None


def volume_metrics(predicted_prob: torch.Tensor, reference_volume: torch.Tensor) -> Dict[str, float]:
    """Normalised 3D distribution agreement on the raw 32^3 grid."""
    predicted = predicted_prob.double().reshape(-1)
    reference = reference_volume.double().reshape(-1)
    predicted = predicted / predicted.sum().clamp_min(1e-30)
    reference = reference / reference.sum().clamp_min(1e-30)
    tv = float(torch.abs(predicted - reference).sum() / 2.0)
    cosine = float(torch.dot(predicted, reference) / (predicted.norm() * reference.norm()).clamp_min(1e-30))
    # Centroid offset in voxels; a compact summary of bulk misplacement.
    grid = torch.tensor(volume_grid(predicted_prob.shape[-1]), dtype=torch.float64)
    centroid_pred = (predicted.unsqueeze(-1) * grid).sum(0)
    centroid_ref = (reference.unsqueeze(-1) * grid).sum(0)
    return {
        "normalized_3d_tv": tv,
        "normalized_3d_cosine": cosine,
        "centroid_offset_voxels": float((centroid_pred - centroid_ref).norm()),
    }


def volume_grid(size: int) -> np.ndarray:
    axis = np.arange(size, dtype=np.float64)
    zz, yy, xx = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([zz, yy, xx], axis=-1).reshape(-1, 3)


def projection_agreement(predicted_prob: torch.Tensor, mass_proj: torch.Tensor, cameras) -> List[Dict[str, float]]:
    rows = []
    # project_mass expects the model's (B, 1, D, D, D) tensor shape.
    volume = predicted_prob.double().reshape(1, 1, *predicted_prob.shape)
    for index, camera in enumerate(cameras):
        projected = project_mass(volume, camera)["image"].reshape(-1).double()
        observed = mass_proj[index].double().reshape(-1)
        projected_normalised = projected / projected.sum().clamp_min(1e-30)
        observed_normalised = observed / observed.sum().clamp_min(1e-30)
        correlation = (
            float(torch.corrcoef(torch.stack([projected_normalised, observed_normalised]))[0, 1])
            if projected_normalised.std() > 0 and observed_normalised.std() > 0 else None
        )
        rows.append({
            "view": index,
            "pearson_r": correlation,
            "normalized_tv": float(torch.abs(projected_normalised - observed_normalised).sum() / 2.0),
        })
    return rows


def run_inference(args) -> Dict:
    started = time.time()
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "frames").mkdir(exist_ok=True)
    (output_dir / "volumes").mkdir(exist_ok=True)

    checkpoint_path = Path(args.checkpoint)
    model, config, checkpoint = load_checkpoint(checkpoint_path, args.checkpoint_sha256)
    checkpoint_sha = _sha256(checkpoint_path)
    strict_load = {
        "strict": True,
        "sha256": checkpoint_sha,
        "expected_sha256": args.checkpoint_sha256,
        "sha256_matches": (checkpoint_sha == args.checkpoint_sha256) if args.checkpoint_sha256 else None,
        "n_tensors": len(model.state_dict()),
        "config": config.to_dict(),
    }

    pilot = _load_trainer()
    galaxies = pilot.load_cohort(Path(args.cohort_manifest), Path(args.cache_dir))
    manifest_doc = json.loads(Path(args.cohort_manifest).read_text())
    bands, views = pilot.resolve_channel_metadata(manifest_doc, galaxies)
    tensors = {
        sid: pilot.to_tensors(example, GCBPUConfig(out_vox=config.out_vox, image_size=config.image_size,
                                                   image_channels=example["images"].shape[1] + 1))
        for sid, example in galaxies.items()
    }
    split_ids = checkpoint.get("split_ids") or {key: [] for key in ("train", "validation", "test")}
    test_ids = [str(sid) for sid in split_ids.get("test", [])]
    if args.test_ids:
        requested = [value.strip() for value in args.test_ids.split(",") if value.strip()]
        missing = [sid for sid in requested if sid not in test_ids]
        if missing:
            raise SystemExit(f"requested galaxies are not in the checkpoint's test split: {missing}")
        test_ids = requested
    if not test_ids:
        raise SystemExit("checkpoint records no test split; refusing to invent held-out galaxies")

    baseline_log_mass = float(np.mean([math.log10(tensors[sid]["total_mass"]) for sid in split_ids.get("train", [])]))
    # The training script's own evaluator: identical tensorisation, identical metrics.
    matched = pilot.evaluate(model, tensors, test_ids, config, baseline_log_mass)
    shuffled = pilot.evaluate(model, tensors, test_ids, config, baseline_log_mass, shuffle_images=True)

    predictions: Dict[str, Dict] = {}
    predicted_volumes: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for sid in test_ids:
            batch = tensors[sid]
            outputs = model(batch["images"], batch["cameras"], available=batch["available"])
            prob = outputs["prob"].reshape(config.out_vox, config.out_vox, config.out_vox).detach().float()
            predicted_mass = float(10.0 ** outputs["log_mass"][0])
            volume_predicted = prob * predicted_mass
            reference = galaxies[sid]["volume"]
            metrics = volume_metrics(prob, torch.tensor(reference, dtype=torch.float32))
            shadows = projection_agreement(prob, batch["observed_mass_proj"], batch["cameras"])
            row = {
                "subhalo_id": int(sid),
                "predicted_mass_code": predicted_mass,
                "reference_mass_code": float(galaxies[sid]["total_mass"]),
                "signed_log10_mass_error": math.log10(predicted_mass) - math.log10(float(galaxies[sid]["total_mass"])),
                "abs_log10_mass_error": abs(math.log10(predicted_mass) - math.log10(float(galaxies[sid]["total_mass"]))),
                "predicted_total_mass_error_fraction": (predicted_mass - float(galaxies[sid]["total_mass"]))
                / float(galaxies[sid]["total_mass"]),
                "mass_conservation": float(volume_predicted.sum() / max(predicted_mass, 1e-30)),
                "volume_shape": list(prob.shape),
                "volume_finite": bool(torch.isfinite(volume_predicted).all()),
                "volume_non_negative": bool((volume_predicted >= 0).all()),
                "volume_min": float(volume_predicted.min()),
                "volume_max": float(volume_predicted.max()),
                "volume_sum": float(volume_predicted.sum()),
                "mass_in_box_fraction_reference": float(galaxies[sid]["meta"].get("mass_in_box_fraction", float("nan"))),
                "projection_agreement": shadows,
                "log_sigma_total_mass": float(split_uncertainty(outputs["log_sigma"], config.radial_bins)["total_mass"][0])
                if "log_sigma" in outputs else None,
                **metrics,
            }
            predictions[sid] = row
            predicted_volumes[sid] = volume_predicted.numpy().astype(np.float32)
            np.savez_compressed(
                output_dir / "volumes" / f"{sid}_predicted_mass_volume.npz",
                volume=volume_predicted.numpy().astype(np.float32),
                prob=prob.numpy().astype(np.float32),
                predicted_mass_code=np.float64(predicted_mass),
                reference_mass_code=np.float64(float(galaxies[sid]["total_mass"])),
                band_order=np.array(bands),
                view_order=np.array(views),
                cameras=np.array([[camera.rotation for camera in batch["cameras"]]], dtype=np.float64).reshape(-1, 3, 3),
                note=np.array("raw model resolution 32^3; no smoothing applied"),
            )

    matched_rows = {int(row["subhalo_id"]): row for row in matched["per_galaxy"]}
    shuffled_rows = {int(row["subhalo_id"]): row for row in shuffled["per_galaxy"]}
    for sid, row in predictions.items():
        match = matched_rows[int(sid)]
        row["training_evaluator_cross_check"] = {
            "abs_log10_mass_error_training_evaluator": match["abs_log10_mass_error"],
            "agrees_with_direct_inference": abs(match["abs_log10_mass_error"] - row["abs_log10_mass_error"]) < 1e-6,
            "shape_tv": match["shape_tv"],
            "projection_correlation": match["projection_correlation"],
            "sigma_log10_mass_dex": match["sigma_log10_mass_dex"],
            "within_1sigma": match["within_1sigma"],
        }
        row["shuffled_control"] = {
            "abs_log10_mass_error": shuffled_rows[int(sid)]["abs_log10_mass_error"],
            "signed_log10_mass_error": shuffled_rows[int(sid)]["signed_log10_mass_error"],
            "shape_tv": shuffled_rows[int(sid)]["shape_tv"],
            "projection_correlation": shuffled_rows[int(sid)]["projection_correlation"],
        }

    training_record = None
    record_path = Path(args.training_record) if args.training_record else None
    if record_path and record_path.is_file():
        record = json.loads(record_path.read_text())
        training_record = {
            "path": str(record_path),
            "run_id": record.get("run_id"),
            "checkpoint_sha256": record.get("checkpoint", {}).get("sha256"),
            "test_median_abs_log10_mass_error": record["evaluation"]["test"]["aggregate"]["median_abs_log10_mass_error"],
            "test_mean_projection_correlation": record["evaluation"]["test"]["aggregate"]["mean_projection_correlation"],
            "test_shuffled_median_abs_log10_mass_error":
                record["evaluation"]["test_shuffled_control"]["aggregate"]["median_abs_log10_mass_error"],
        }
        reproduced = float(np.median([row["abs_log10_mass_error"] for row in predictions.values()]))
        training_record["reproduced_median_abs_log10_mass_error"] = reproduced
        training_record["reproduced_match"] = abs(reproduced - training_record["test_median_abs_log10_mass_error"]) < 1e-6
        training_record["checkpoint_sha_matches_record"] = (
            training_record["checkpoint_sha256"] == checkpoint_sha
        )

    # ---- render ---------------------------------------------------------- #
    render_started = time.time()
    primary = args.render_galaxy if args.render_galaxy not in ("", "all") else test_ids[0]
    primary_volume = torch.tensor(np.load(output_dir / "volumes" / f"{primary}_predicted_mass_volume.npz")["volume"])
    metadata = [
        f"GCBP-U · subhalo {primary} · predicted stellar mass {predictions[primary]['predicted_mass_code']:.3f} M* (code units)",
        f"volume {config.out_vox}^3 native · trilinear display interpolation only",
        f"checkpoint SHA-256 {checkpoint_sha[:16]}… · commit {os.environ.get('GITHUB_SHA', 'local')[:12]}",
        "predicted intrinsic mass — NOT SKIRT intensity, NOT photometry",
    ]
    still_frame(primary_volume, output_dir / "galfold_reconstruction_still.png", (1920, 1080),
                steps=args.steps_thread, metadata=metadata)
    comparison_figure(galaxies, predicted_volumes, predictions,
                      output_dir / "galfold_input_prediction_reference.png")

    frame_paths: List[Path] = []
    render_note = None
    if not args.skip_video:
        frames = args.frames
        width, height = args.width, args.height
        for index in range(frames):
            progress = index / max(frames - 1, 1)
            if progress < 0.18:                       # opening wide hold, slow drift
                local = progress / 0.18
                azimuth = 18.0 + 14.0 * local
                elevation = 26.0 + 3.0 * local
                frame_scale = 1.35
            elif progress < 0.82:                     # orbital sweep
                local = (progress - 0.18) / 0.64
                eased = 0.5 - 0.5 * math.cos(math.pi * local)
                azimuth = 32.0 + 186.0 * eased
                elevation = 29.0 - 13.0 * eased
                frame_scale = 1.0 + 0.10 * math.sin(math.pi * local)
            else:                                     # final wide shot
                local = (progress - 0.82) / 0.18
                azimuth = 218.0 + 6.0 * local
                elevation = 16.0 - 2.0 * local
                frame_scale = 1.0 + 0.55 * local
            frame = render_frame(primary_volume, azimuth, elevation, width, height,
                                 steps=args.steps_thread, frame_scale=frame_scale)
            image = Image.fromarray((frame.numpy() * 255).astype(np.uint8)).resize((1920, 1080), Image.LANCZOS)
            alpha = min(1.0, progress / 0.10)
            lines = [("GALFOLD", 32, (86, 60))]
            lines += [(text, 16, (86, 108 + 24 * offset)) for offset, text in enumerate(metadata)]
            image = _overlay(image, lines, alpha)
            path = output_dir / "frames" / f"frame_{index:04d}.png"
            image.save(path)
            frame_paths.append(path)
            if index % 24 == 0:
                print(f"  rendered frame {index + 1}/{frames}", flush=True)
        if frame_paths:
            render_note = _encode_video(frame_paths, output_dir / "galfold_cinematic_reconstruction.mp4", args.fps)
            if render_note is None and args.keep_frames == "no":
                for path in frame_paths:
                    path.unlink()
    render_seconds = time.time() - render_started

    aggregate = {
        "n_galaxies": len(predictions),
        "median_abs_log10_mass_error": float(np.median([row["abs_log10_mass_error"] for row in predictions.values()])),
        "max_abs_log10_mass_error": float(np.max([row["abs_log10_mass_error"] for row in predictions.values()])),
        "mean_normalized_3d_tv": float(np.mean([row["normalized_3d_tv"] for row in predictions.values()])),
        "mean_normalized_3d_cosine": float(np.mean([row["normalized_3d_cosine"] for row in predictions.values()])),
        "mean_centroid_offset_voxels": float(np.mean([row["centroid_offset_voxels"] for row in predictions.values()])),
        "mean_projection_pearson_r": _safe_mean([
            _safe_mean([view["pearson_r"] for view in row["projection_agreement"] if view["pearson_r"] is not None])
            for row in predictions.values()
        ]),
        "mass_conservation_max_abs_deviation": float(np.max([abs(row["mass_conservation"] - 1.0) for row in predictions.values()])),
        "all_volumes_finite": bool(all(row["volume_finite"] for row in predictions.values())),
        "all_volumes_non_negative": bool(all(row["volume_non_negative"] for row in predictions.values())),
        "shuffled_control_median_abs_log10_mass_error": float(np.median([
            row["shuffled_control"]["abs_log10_mass_error"] for row in predictions.values()
        ])),
    }

    record = {
        "schema": "galfold.cinematic_inference/v1",
        "git_commit": os.environ.get("GITHUB_SHA", "local"),
        "run_id": args.run_id,
        "checkpoint": strict_load,
        "cohort": {
            "manifest_path": str(args.cohort_manifest),
            "manifest_sha256": _sha256(Path(args.cohort_manifest)),
            "n_galaxies_in_cache": len(galaxies),
            "test_ids": test_ids,
            "train_ids": [str(sid) for sid in split_ids.get("train", [])],
            "bands": bands,
            "views": views,
            "selection": "held-out test split recorded in the checkpoint; no retraining, no re-selection",
        },
        "hardware": {
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "python": sys.version.split()[0],
            "precision": "fp32",
        },
        "inference": {
            "duration_seconds": round(time.time() - started - render_seconds, 3),
            "render_duration_seconds": round(render_seconds, 3),
            "mode": "eval, no_grad, checkpoint loaded from artifact",
            "strict_state_dict_load": True,
        },
        "per_galaxy": [predictions[sid] for sid in test_ids],
        "aggregate": aggregate,
        "training_record_comparison": training_record,
        "render": {
            "source": "predicted stellar-mass volume (prob x predicted mass)",
            "render_galaxy": primary,
            "resolution": [1920, 1080] if not args.skip_video else None,
            "render_grid": [args.width, args.height],
            "fps": args.fps,
            "frames": 0 if args.skip_video else args.frames,
            "ray_steps": args.steps_thread,
            "interpolation": "trilinear on display rays; scientific grid stays 32^3 and all metrics use raw voxels",
            "display_centring": "rays are shifted by the volume's mass centroid for framing; voxels and metrics are unchanged",
            "framing": "ray plane spans 2.6x the radius containing 90% of predicted mass, scaled per shot",
            "video_path": str(output_dir / "galfold_cinematic_reconstruction.mp4"),
            "video_written": (output_dir / "galfold_cinematic_reconstruction.mp4").is_file(),
            "note": render_note,
            "colour_map": "indigo → magenta → gold (false colour, not photometric)",
        },
        "limitations": [
            "Four held-out galaxies from a 24-galaxy development cohort; no population claim.",
            "3D reconstruction is not unique: many volumes project to the same images.",
            "Inputs are synthetic SKIRT renders (log-scaled, self-normalised), not observations.",
            "Mass conservation is an internal property of the decoder output, not evidence that the true mass is correct.",
            "Rendered imagery uses display interpolation and a false-colour transfer function; it is not quantitative.",
        ],
        "validation_checks": {
            "checkpoint_hash_verified": strict_load["sha256_matches"],
            "strict_state_dict_load": True,
            "galaxy_ids_match_checkpoint_test_split": all(str(sid) in [str(x) for x in split_ids.get("test", [])] for sid in test_ids),
            "outputs_finite": aggregate["all_volumes_finite"],
            "outputs_non_negative": aggregate["all_volumes_non_negative"],
            "mass_conservation_within_1e-3": aggregate["mass_conservation_max_abs_deviation"] < 1e-3,
            "reproduces_training_record": (training_record or {}).get("reproduced_match"),
        },
    }
    (output_dir / "inference_validation.json").write_text(json.dumps(record, indent=2))
    write_report(record, output_dir / "inference_validation_report.md")
    print(json.dumps({"aggregate": aggregate, "render": record["render"]["video_written"]}, indent=2))
    return record


def write_report(record: Dict, path: Path) -> None:
    rows = record["per_galaxy"]
    aggregate = record["aggregate"]
    comparison = record.get("training_record_comparison") or {}
    lines = [
        "# GCBP-U cinematic inference and validation",
        "",
        f"- **Checkpoint SHA-256**: `{record['checkpoint']['sha256']}`  (verified: {record['checkpoint']['sha256_matches']})",
        f"- **Git commit**: `{record['git_commit']}`",
        f"- **Run ID**: `{record['run_id']}`",
        f"- **Hardware**: {record['hardware']['device']} / {record['hardware']['precision']} / torch {record['hardware']['torch']}",
        f"- **Inference duration**: {record['inference']['duration_seconds']} s (render {record['inference']['render_duration_seconds']} s)",
        f"- **Test galaxies**: {', '.join(str(sid) for sid in record['cohort']['test_ids'])}",
        f"- **Cohort manifest SHA-256**: `{record['cohort']['manifest_sha256']}`",
        "",
        "## Held-out results (per galaxy)",
        "",
        "| subhalo | predicted M* | reference M* | signed error (dex) | 3D TV | 3D cosine | centroid offset (vox) | proj r | mass conservation | shuffled err (dex) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['subhalo_id']} | {row['predicted_mass_code']:.4f} | {row['reference_mass_code']:.4f} | "
            f"{row['signed_log10_mass_error']:+.3f} | {row['normalized_3d_tv']:.3f} | {row['normalized_3d_cosine']:.3f} | "
            f"{row['centroid_offset_voxels']:.2f} | "
            f"{'n/a' if _safe_mean([v['pearson_r'] for v in row['projection_agreement']]) is None else format(_safe_mean([v['pearson_r'] for v in row['projection_agreement']]), '.3f')} | "
            f"{row['mass_conservation']:.6f} | {row['shuffled_control']['abs_log10_mass_error']:.3f} |"
        )
    lines += [
        "",
        "## Aggregate",
        "",
        f"- median abs mass error: **{aggregate['median_abs_log10_mass_error']:.4f} dex** (max {aggregate['max_abs_log10_mass_error']:.3f})",
        f"- mean normalized 3D TV: {aggregate['mean_normalized_3d_tv']:.4f}; mean cosine: {aggregate['mean_normalized_3d_cosine']:.4f}",
        f"- mean matched-camera projection Pearson r: "
        f"{'n/a (flat projection, no measurable contrast)' if aggregate['mean_projection_pearson_r'] is None else format(aggregate['mean_projection_pearson_r'], '.4f')}",
        f"- mass conservation max |deviation|: {aggregate['mass_conservation_max_abs_deviation']:.2e}",
        f"- all volumes finite: {aggregate['all_volumes_finite']}; non-negative: {aggregate['all_volumes_non_negative']}",
        f"- shuffled-input control median error: {aggregate['shuffled_control_median_abs_log10_mass_error']:.4f} dex",
        "",
        "## Reproduction of the training record",
        "",
    ]
    if comparison:
        lines += [
            f"- training record test median: {comparison['test_median_abs_log10_mass_error']:.4f} dex (run {comparison['run_id']})",
            f"- reproduced here: {comparison['reproduced_median_abs_log10_mass_error']:.4f} dex — match: **{comparison['reproduced_match']}**",
            f"- checkpoint SHA agrees with the training record: {comparison['checkpoint_sha_matches_record']}",
        ]
    else:
        lines.append("- no training record supplied for comparison")
    lines += [
        "",
        "## Render",
        "",
        f"- `{record['render']['video_path']}` (written: {record['render']['video_written']}, "
        f"{record['render']['frames']} frames @ {record['render']['fps']} fps, {record['render']['resolution']})",
        f"- source: {record['render']['source']}",
        f"- interpolation: {record['render']['interpolation']}",
        f"- colour: {record['render']['colour_map']}",
    ]
    if record["render"].get("note"):
        lines.append(f"- render note: {record['render']['note']}")
    lines += ["", "## Validation checks", ""]
    for key, value in record["validation_checks"].items():
        lines.append(f"- {key}: **{value}**")
    lines += ["", "## Limitations", ""]
    lines += [f"- {item}" for item in record["limitations"]]
    lines += [
        "",
        "The render is a visualisation of the model's predicted intrinsic stellar-mass volume. It is not a "
        "photometric image, not SKIRT intensity, and a plausible-looking volume does not demonstrate that the "
        "3D reconstruction is correct or unique.",
        "",
    ]
    path.write_text("\n".join(lines))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-sha256", default=None)
    parser.add_argument("--cohort-manifest", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--training-record", default=None)
    parser.add_argument("--out", default="docs/evidence/cinematic_inference")
    parser.add_argument("--run-id", default="local")
    parser.add_argument("--test-ids", default=None)
    parser.add_argument("--render-galaxy", default="all")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--frames", type=int, default=168)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--steps-thread", type=int, default=64)
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--keep-frames", default="no")
    args = parser.parse_args(argv)
    run_inference(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
