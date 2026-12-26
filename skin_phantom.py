"""Voxel model of skin: epidermis with random melanin patches above a dermis with blood."""
from pathlib import Path
import numpy as np

_T = np.loadtxt(Path(__file__).with_name("haemoglobin.csv"), delimiter=",", skiprows=2)


def melanin_patches(ny, nx, size, count=8, r_min=0.25, r_max=0.70, irregularity=0.45, seed=7):
    """Boolean map (ny, nx) of random star-shaped patches on a square of side `size` (mm)."""
    rng = np.random.default_rng(seed)
    c = (np.arange(nx) + 0.5) * size / nx, (np.arange(ny) + 0.5) * size / ny
    X, Y = np.meshgrid(*c)
    mask = np.zeros((ny, nx), bool)
    for _ in range(count):
        cx, cy = rng.uniform(r_max, size - r_max, 2)
        k = rng.integers(6, 12)
        ang = np.sort(rng.uniform(0, 2 * np.pi, k))
        rad = rng.uniform(r_min, r_max) * (1 + irregularity * rng.uniform(-1, 1, k))
        mask |= np.hypot(X - cx, Y - cy) < np.interp(np.arctan2(Y - cy, X - cx) % (2 * np.pi), ang, rad, period=2 * np.pi)
    return mask


def absorption(wl, mask, dz=0.025, depth=1.1, melanin=0.20, blood=0.01, saturation=0.75):
    """Voxel absorption (1/mm) at wl (nm): 50 um clear epidermis, 50 um with patches, dermis."""
    oxy, deoxy = (np.interp(wl, _T[:, 0], _T[:, i]) / 10 for i in (1, 2))
    base = (0.244 + 85.3 * np.exp(-(wl - 154) / 66.2)) / 10
    nz = int(round(depth / dz))
    z = (np.arange(nz) + 0.5) * dz
    mua = np.full((nz,) + mask.shape, base)
    mua[(z > 0.05) & (z < 0.10)] += melanin * 6.6e10 * wl**-3.33 * mask
    mua[z > 0.10] += blood * (saturation * oxy + (1 - saturation) * deoxy)
    return mua


def reduced_scattering(wl):
    """Average skin (1/mm): 4.6*(wl/500 nm)^-1.421."""
    return 4.6 * (wl / 500)**-1.421
