"""How 4 mm x 4 mm of skin with melanin patches looks in daylight (about a minute on 4 cores)."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from daylight import WL, to_srgb
from skin_phantom import absorption, melanin_patches, reduced_scattering
from voxel_mc import simulate

SIZE, NPIX, PHOTONS, G = 4.0, 40, 60_000, 0.8


def one(wl):
    mask = melanin_patches(NPIX, NPIX, SIZE)
    p = SIZE / NPIX
    return simulate(absorption(wl, mask), (0.025, p, p), reduced_scattering(wl) / (1 - G), G, photons=PHOTONS, seed=int(wl))


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(one, WL))
    cube, mask = np.array([r[0] for r in res]), melanin_patches(NPIX, NPIX, SIZE)
    rgb = to_srgb(cube)
    np.savez_compressed("result.npz", wavelength_nm=WL, reflectance=cube, srgb=rgb, patches=mask)
    print(f"patches cover {100*mask.mean():.0f} % of the surface\n nm   R outside  R in patches")
    for l, c in zip(WL, cube):
        print(f"{l:4.0f}   {c[~mask].mean():.3f}      {c[mask].mean():.3f}")
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.8)); e = [0, SIZE, 0, SIZE]
        ax[0].imshow(mask, origin="lower", extent=e, cmap="Greys"); ax[0].set_title("melanin patches")
        ax[1].imshow(rgb, origin="lower", extent=e, interpolation="bilinear"); ax[1].set_title("appearance in daylight (D65)")
        ax[2].plot(WL, cube[:, ~mask].mean(1), label="outside patches"); ax[2].plot(WL, cube[:, mask].mean(1), label="in patches")
        ax[2].set(xlabel="wavelength (nm)", ylabel="reflectance"); ax[2].legend()
        for a in ax[:2]:
            a.set(xlabel="x (mm)", ylabel="y (mm)")
        fig.tight_layout(); fig.savefig("example.png", dpi=130)
    except ImportError:
        print("matplotlib not installed: numbers are in result.npz")
