"""Checks against a published slab result, exact absorption and symmetry."""
import numpy as np
from daylight import WL, to_srgb
from skin_phantom import melanin_patches
from voxel_mc import simulate

# Matched slab, albedo 0.9, g = 0.75, optical thickness 2 (van de Hulst 1980): R 0.09739, T 0.66096
img, r = simulate(np.full((4, 3, 3), 1.0), (0.05, 1, 1), 9.0, 0.75, 1.0, 150_000)
assert abs(r["Rd"] - 0.09739) < 0.003 and abs(r["T"] - 0.66096) < 0.005, r
assert abs(img.mean() - r["Rd"]) < 1e-12 and abs(r["Rd"] + r["T"] + r["A"] + r["specular"] - 1) < 0.003, "energy"
# Two different layers, nearly no scattering: Beer-Lambert law
m = np.zeros((2, 1, 1)); m[0], m[1] = 1.0, 3.0
r = simulate(m, (0.2, 1, 1), 1e-9, 0.5, 1.0, 100_000)[1]
assert abs(r["T"] - np.exp(-0.8)) < 0.005, r
# A dark half must look darker, and the bright half must match on both sides of the seam
m = np.zeros((10, 10, 10)); m[:2, :, 5:] = 5.0
img, _ = simulate(m, (0.1, 0.5, 0.5), 20.0, 0.8, photons=60_000)
assert img[:, 6:9].mean() < 0.5 * img[:, 1:4].mean() and abs(img[:, 0].mean() / img[:, 4].mean() - 1) < 0.08
assert np.allclose(to_srgb(np.ones((WL.size, 1, 1))), 1, atol=0.01), "white stays white"
assert 0.02 < melanin_patches(40, 40, 4.0).mean() < 0.6
print("PASS skin-appearance-voxel-mc")
