"""C. Geometry-aware lifting tests with an independent oracle."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from galfold.geolift.lifting import (GeometryAwareLifting, view_pixel_coords,
                                     volume_view_basis)


def _oracle_expected(grid, half_extent, image_size, basis, image):
    """Independent per-voxel bilinear lookup implemented with explicit loops."""
    step = 2 * half_extent / grid
    out = []
    for iz in range(grid):
        for iy in range(grid):
            for ix in range(grid):
                x = (ix + 0.5) * step - half_extent
                y = (iy + 0.5) * step - half_extent
                z = (iz + 0.5) * step - half_extent
                p = np.array([x, y, z])
                u, v = p @ basis[:, 0], p @ basis[:, 1]
                iv = (u + half_extent) / (2 * half_extent / image_size) - 0.5
                iu = (v + half_extent) / (2 * half_extent / image_size) - 0.5
                # bilinear at (iv=row from u, iu=col from v) matching views[row, col]
                iv = np.clip(iv, 0, image_size - 1); iu = np.clip(iu, 0, image_size - 1)
                r0, c0 = int(np.floor(iv)), int(np.floor(iu))
                r1, c1 = min(r0 + 1, image_size - 1), min(c0 + 1, image_size - 1)
                fr, fc = iv - r0, iu - c0
                val = (image[r0, c0] * (1 - fr) * (1 - fc) + image[r1, c0] * fr * (1 - fc) +
                        image[r0, c1] * (1 - fr) * fc + image[r1, c1] * fr * fc)
                out.append(val)
    return np.array(out)


def test_view_pixel_coords_matches_oracle():
    grid, image_size, E = 8, 16, 10.0
    rng = np.random.default_rng(3)
    basis = volume_view_basis(2).numpy()  # LOS = z axis of the volume frame
    image = rng.normal(size=(image_size, image_size))
    lift = GeometryAwareLifting(grid=grid, half_extent=E)
    feats = {1: [torch.from_numpy(image).float().unsqueeze(0)]}
    vb = volume_view_basis(2).unsqueeze(0).unsqueeze(0)  # (1, 1, 3, 3)
    out = lift.forward(feats, image_size, view_bases=vb, scale=1)
    expected = _oracle_expected(grid, E, image_size, basis, image)
    got = out["singles"][0, :, 0].numpy()
    assert np.abs(got - expected).max() < 2e-4


def test_roundtrip_projection_lifting_consistency():
    """A delta voxel mass lifts back to the image pixel containing its projection."""
    grid, image_size, E = 8, 8, 16.0
    image = np.zeros((image_size, image_size))
    # central voxel (4, 4, 4) projects to central pixel for every view basis
    image[4, 4] = 1.0
    lift = GeometryAwareLifting(grid=grid, half_extent=E)
    feats = {1: [torch.from_numpy(image).float().unsqueeze(0)]}
    out = lift.forward(feats, image_size, scale=1)
    # cell (4,4,4) linear index in (z, y, x) order
    idx = (4 * 8 + 4) * 8 + 4
    assert float(out["singles"][0, idx, 0]) > 0.7
    # corner voxel projects to corner region
    corner = (7 * 8 + 7) * 8 + 7
    assert float(out["singles"][0, corner, 0]) < 0.35


def test_missing_view_averaging():
    grid, image_size, E = 8, 8, 16.0
    image = np.ones((image_size, image_size))
    lift = GeometryAwareLifting(grid=grid, half_extent=E)
    feats = {1: [torch.from_numpy(image).float().unsqueeze(0)] * 3}
    vm = torch.tensor([[1.0, 1.0, 1.0]])
    out_all = lift.forward(feats, image_size, view_mask=vm, scale=1)
    vm2 = torch.tensor([[1.0, 0.0, 0.0]])
    out_one = lift.forward(feats, image_size, view_mask=vm2, scale=1)
    # single-view mean equals the all-valid mean when maps are identical
    assert torch.allclose(out_all["singles"], out_one["singles"], atol=1e-6)
    assert float(out_all["support"].min()) == 3.0


def test_gradient_flows_through_lifting():
    grid, image_size, E = 8, 8, 16.0
    lift = GeometryAwareLifting(grid=grid, half_extent=E)
    image = torch.rand(1, image_size, image_size, requires_grad=True)
    feats = {1: [image]}
    out = lift.forward(feats, image_size, scale=1)
    out["singles"].sum().backward()
    assert image.grad is not None and float(image.grad.abs().sum()) > 0


def test_volume_view_basis_convention():
    for a in range(3):
        b = volume_view_basis(a)
        det = float(torch.det(b))
        assert det in (1.0, -1.0)  # bookkeeping permutation in the volume frame
        assert torch.allclose(torch.det(b @ b.T), torch.tensor(1.0))  # orthonormal
        # LOS is the integrated axis
        assert torch.allclose(b[:, 2], torch.eye(3)[a])
        others = [i for i in range(3) if i != a]
        assert torch.allclose(b[:, 0], torch.eye(3)[others[0]])
        assert torch.allclose(b[:, 1], torch.eye(3)[others[1]])
