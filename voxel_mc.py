"""Monte Carlo image of skin whose pigment varies from place to place (NumPy only)."""
import numpy as np


def simulate(mua, voxel, mus, g=0.8, n=1.34, photons=40_000, seed=0, w_min=1e-3):
    """Diffuse reflectance image under uniform, perpendicular light.

    mua    absorption (1/mm), array (nz, ny, nx); z = 0 is the surface
    voxel  voxel size (dz, dy, dx) in mm; mus scattering (1/mm), the same everywhere
    Returns R(ny, nx): reflected fraction of the light falling on each pixel (without the
    mirror reflection), and a dict with the overall Rd, T, A, specular (they sum to 1).
    The block repeats sideways; light leaving the bottom is lost. Delta tracking is used, so
    photons need not stop at voxel faces.
    """
    rng = np.random.default_rng(seed)
    nz, ny, nx = mua.shape
    dz, dy, dx = voxel
    D, sizeY, sizeX = nz * dz, ny * dy, nx * dx
    mut, rs = mus + mua.max(), ((n - 1) / (n + 1))**2
    N = photons
    x, y, z = rng.random(N) * sizeX, rng.random(N) * sizeY, np.zeros(N)
    ux, uy, uz, w = np.zeros(N), np.zeros(N), np.ones(N), np.full(N, 1 - rs)
    img, T, A = np.zeros((ny, nx)), 0.0, 0.0
    while w.size:
        s = -np.log(1 - rng.random(w.size)) / mut
        hit = z + s * uz < 0
        if hit.any():
            d = np.where(hit, -z / np.where(hit, uz, -1), 0)
            x, y, s = x + d * ux, y + d * uy, s - d
            z = np.where(hit, 0, z)
            c1 = np.abs(uz)
            s2 = n * np.sqrt(np.clip(1 - c1**2, 0, None))
            c2 = np.sqrt(np.clip(1 - s2**2, 0, None))
            R = 0.5 * (((n * c1 - c2) / (n * c1 + c2))**2 + ((n * c2 - c1) / (n * c2 + c1 + 1e-300))**2)
            out = hit & (rng.random(w.size) >= np.where(s2 >= 1, 1, R))
            np.add.at(img, ((y[out] % sizeY / dy).astype(int) % ny, (x[out] % sizeX / dx).astype(int) % nx), w[out])
            uz = np.where(hit, -uz, uz)
            x, y, z, ux, uy, uz, w, s = (v[~out] for v in (x, y, z, ux, uy, uz, w, s))
        x, y, z = x + s * ux, y + s * uy, z + s * uz
        low = z >= D
        T += w[low].sum()
        x, y, z, ux, uy, uz, w = (v[~low] for v in (x, y, z, ux, uy, uz, w))
        a = mua[(z / dz).astype(int), (y % sizeY / dy).astype(int) % ny, (x % sizeX / dx).astype(int) % nx]
        A += (w * a / mut).sum()
        w = w * (1 - a / mut)
        sc = rng.random(w.size) < mus / (mut - a)                  # otherwise a virtual collision
        u = rng.random(w.size)
        f = (1 - g * g) / (1 - g + 2 * g * u)
        ct = np.clip((1 + g * g - f * f) / (2 * g), -1, 1)
        st, ph = np.sqrt(1 - ct**2), 2 * np.pi * rng.random(w.size)
        cp, sp, q = np.cos(ph), np.sin(ph), np.sqrt(np.clip(1 - uz**2, 0, None))
        v = q < 1e-6
        qs = np.where(v, 1, q)
        nxu = np.where(v, st * cp, st * (ux * uz * cp - uy * sp) / qs + ux * ct)
        nyu = np.where(v, st * sp, st * (uy * uz * cp + ux * sp) / qs + uy * ct)
        nzu = np.where(v, np.sign(uz) * ct, -st * cp * q + uz * ct)
        ux, uy, uz = np.where(sc, nxu, ux), np.where(sc, nyu, uy), np.where(sc, nzu, uz)
        faint = w < w_min
        keep = ~faint | (rng.random(w.size) < 0.1)
        w = np.where(faint, 10 * w, w)
        x, y, z, ux, uy, uz, w = (v[keep] for v in (x, y, z, ux, uy, uz, w))
    return img / N * nx * ny, dict(Rd=img.sum() / N, T=T / N, A=A / N, specular=rs)
