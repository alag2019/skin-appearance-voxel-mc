# -*- coding: utf-8 -*-
"""
3D voxelised skin phantom with random melanin patches, and a simulation of how
the skin surface (top x-y view) looks under ordinary daylight (CIE D65).

Model (Jacques-style effective optical properties)
--------------------------------------------------
Cuboid dx x dy x dz.  x, y are the horizontal skin-surface axes, z is depth.
Three stacked layers:

    Layer 1  Upper epidermis   d1 = 50 um    homogeneous
    Layer 2  Lower epidermis   d2 = 50 um    background homogeneous + random
                                             polygonal MELANIN patches (full d2
                                             thickness).  Melanin ABSORPTION is
                                             applied ONLY inside the patches;
                                             scattering stays homogeneous.
    Layer 3  Dermis            d3 = 1.0 mm   homogeneous (blood + water)

Because the melanin patches vary in the x-y plane, a layered (mcml) Monte Carlo
cannot represent them -- this uses the VOXEL Monte Carlo, xopto.mcvox.

Spectra are taken from spectralLIB.mat (Jacques 2013), which provides, on a
300-1000 nm / 1 nm grid:
    musp      reduced scattering coefficient  mu_s'  [1/cm]
    muaoxy    oxy-haemoglobin absorption             [1/cm] (per unit vol. frac.)
    muadeoxy  deoxy-haemoglobin absorption           [1/cm]
    muawater  water absorption                       [1/cm]
    muafat    fat absorption                         [1/cm]
    muamel    melanosome absorption                  [1/cm]

Outputs
-------
    skin_daylight_rgb.png        true-colour top x-y view under D65 daylight
    melanin_patches_xy.png       2D x-y cross-section of the melanin patches
    phantom_cross_sections.png   vertical x-z / y-z sections of the 3 layers
    skin_3d_melanin_daylight.npz raw reflectance cube + geometry

Author: generated for G. Alagappan
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from scipy.io import loadmat, savemat

# ---------------------------------------------------------------------------
# Compatibility patch for PyXOpto on newer SciPy versions
# ---------------------------------------------------------------------------
import scipy.integrate
if not hasattr(scipy.integrate, "simps"):
    from scipy.integrate import simpson
    scipy.integrate.simps = simpson

from xopto.cl import clinfo
from xopto.mcvox import mc                 # <-- VOXEL Monte Carlo (not mcml)

# ===========================================================================
# 0.  USER PARAMETERS
# ===========================================================================
HERE = os.path.dirname(os.path.abspath(__file__))
SPECTRAL_LIB = os.path.join(HERE, "spectralLIB.mat")

# ---- phantom size (metres) -------------------------------------------------
DX = 4.0e-3        # surface width  (x)
DY = 4.0e-3        # surface depth  (y)
D1 = 50.0e-6       # upper epidermis thickness
D2 = 50.0e-6       # lower epidermis thickness (contains melanin patches)
D3 = 1.0e-3        # dermis thickness
DZ = D1 + D2 + D3  # total depth

# ---- voxel resolution ------------------------------------------------------
BIN_XY = 20.0e-6   # lateral voxel size (x, y)
BIN_Z  = 10.0e-6   # vertical voxel size (resolves the 50 um layers)

# ---- refractive indices ----------------------------------------------------
N_AIR    = 1.0     # daylight arrives from air -> real air/skin boundary
N_TISSUE = 1.34
G        = 0.90    # Henyey-Greenstein anisotropy (all tissue layers)

# ---- Jacques-style tissue composition (volume fractions) -------------------
# Epidermis (layers 1 and 2 background): essentially bloodless, some water,
# NO melanin (melanin lives only in the patches).
EPI_WATER   = 0.20
# Melanin patch = lower-epidermis background + melanosome absorption.
PATCH_MEL   = 0.20     # melanosome volume fraction inside a patch (0..1)
# Dermis: perfused, hydrated, no melanin.
DERM_BLOOD  = 0.010    # blood volume fraction
DERM_SO2    = 0.75     # oxygen saturation
DERM_WATER  = 0.65

# ---- melanin-patch geometry ------------------------------------------------
N_PATCHES        = 8          # number of random polygonal patches
PATCH_MIN_R      = 0.25e-3    # min mean radius of a patch (m)
PATCH_MAX_R      = 0.70e-3    # max mean radius of a patch (m)
PATCH_VERTS      = (6, 11)    # (min, max) polygon vertices
PATCH_IRREG      = 0.45       # 0 = regular polygon, 1 = very jagged
RNG_SEED         = 7          # reproducible patches

# ---- spectral / Monte Carlo controls ---------------------------------------
WL_START_NM = 400.0
WL_STOP_NM  = 700.0
WL_STEP_NM  = 10.0
NPHOTONS    = 1e5            # per wavelength; raise to 1e6-1e8 for a cleaner image
CL_PLATFORM = None           # e.g. 'nvidia', 'amd', 'intel'; None -> first GPU

WAVELENGTHS_NM = np.arange(WL_START_NM, WL_STOP_NM + 1e-9, WL_STEP_NM)


# ===========================================================================
# 1.  OPTICAL PROPERTIES  (from spectralLIB.mat, Jacques style)
# ===========================================================================
def load_spectral_library(path=SPECTRAL_LIB):
    """Return interpolators (in 1/m) for every chromophore + musp."""
    m = loadmat(path)
    nm = m["nmLIB"].ravel().astype(float)          # wavelength grid [nm]

    def interp(key):
        # library values are in 1/cm -> convert to 1/m (x100)
        y = m[key].ravel().astype(float) * 100.0
        return lambda w_nm: np.interp(w_nm, nm, y)

    return {
        "musp":     interp("musp"),        # reduced scattering  [1/m]
        "muaoxy":   interp("muaoxy"),      # per unit blood vol. frac.
        "muadeoxy": interp("muadeoxy"),
        "muawater": interp("muawater"),
        "muafat":   interp("muafat"),
        "muamel":   interp("muamel"),      # per unit melanosome vol. frac.
    }


def layer_optical_properties(wavelength_nm, lib):
    """
    Effective (mua, mus) in 1/m for every material at one wavelength.

    Returns a dict keyed by material name.  Melanin absorption appears ONLY in
    the 'patch' material.  mu_s is obtained from Jacques mu_s' as
    mu_s = mu_s' / (1 - g).
    """
    musp = float(lib["musp"](wavelength_nm))
    mus  = musp / (1.0 - G)                # same reduced scattering everywhere

    mua_water = float(lib["muawater"](wavelength_nm))
    mua_oxy   = float(lib["muaoxy"](wavelength_nm))
    mua_deo   = float(lib["muadeoxy"](wavelength_nm))
    mua_mel   = float(lib["muamel"](wavelength_nm))

    # --- epidermis (layer 1 and layer-2 background): water only, no melanin ---
    mua_epi = EPI_WATER * mua_water

    # --- melanin patch: epidermis background + melanosome absorption ----------
    mua_patch = mua_epi + PATCH_MEL * mua_mel

    # --- dermis: blood (oxy/deoxy) + water ------------------------------------
    mua_derm = (DERM_BLOOD * (DERM_SO2 * mua_oxy + (1.0 - DERM_SO2) * mua_deo)
                + DERM_WATER * mua_water)

    return {
        "epidermis": dict(mua=mua_epi,   mus=mus),
        "lower_bg":  dict(mua=mua_epi,   mus=mus),
        "patch":     dict(mua=mua_patch, mus=mus),
        "dermis":    dict(mua=mua_derm,  mus=mus),
    }


# ===========================================================================
# 2.  VOXEL GEOMETRY + RANDOM MELANIN PATCHES
# ===========================================================================
def build_axes():
    nx = int(round(DX / BIN_XY))
    ny = int(round(DY / BIN_XY))
    nz = int(round(DZ / BIN_Z))
    xaxis = mc.mcgeometry.Axis(start=-DX / 2, stop=DX / 2, n=nx)
    yaxis = mc.mcgeometry.Axis(start=-DY / 2, stop=DY / 2, n=ny)
    zaxis = mc.mcgeometry.Axis(start=0.0,     stop=DZ,     n=nz)
    return xaxis, yaxis, zaxis


def random_polygon(cx, cy, mean_r, n_verts, irregularity, rng):
    """A random star-shaped polygon centred at (cx, cy). Returns (N,2) verts."""
    angles = np.sort(rng.uniform(0.0, 2 * np.pi, n_verts))
    radii = mean_r * (1.0 + irregularity * rng.uniform(-1.0, 1.0, n_verts))
    radii = np.clip(radii, 0.15 * mean_r, None)
    x = cx + radii * np.cos(angles)
    y = cy + radii * np.sin(angles)
    return np.column_stack([x, y])


def melanin_patch_mask(xaxis, yaxis, rng):
    """Boolean (ny, nx) mask: True where a melanin patch sits in the x-y plane."""
    xc = xaxis.centers
    yc = yaxis.centers
    XX, YY = np.meshgrid(xc, yc)                       # (ny, nx)
    pts = np.column_stack([XX.ravel(), YY.ravel()])

    mask = np.zeros(XX.shape, dtype=bool)
    polygons = []
    margin = PATCH_MAX_R
    for _ in range(N_PATCHES):
        cx = rng.uniform(-DX / 2 + margin, DX / 2 - margin)
        cy = rng.uniform(-DY / 2 + margin, DY / 2 - margin)
        mean_r = rng.uniform(PATCH_MIN_R, PATCH_MAX_R)
        nv = rng.integers(PATCH_VERTS[0], PATCH_VERTS[1] + 1)
        poly = random_polygon(cx, cy, mean_r, nv, PATCH_IRREG, rng)
        polygons.append(poly)
        inside = Path(poly).contains_points(pts).reshape(XX.shape)
        mask |= inside
    return mask, polygons


def build_material_index(xaxis, yaxis, zaxis, patch_mask):
    """
    Integer material index per voxel (nz, ny, nx):
        0 = air (surrounding medium)   <-- reserved by mcvox
        1 = epidermis (layer 1)
        2 = lower-epidermis background (layer 2)
        3 = melanin patch (layer 2)
        4 = dermis (layer 3)
    """
    voxels = mc.mcgeometry.Voxels(xaxis=xaxis, yaxis=yaxis, zaxis=zaxis)
    z, y, x = voxels.meshgrid()                        # each (nz, ny, nx)

    idx = np.zeros(z.shape, dtype=np.int32)            # 0 = air by default
    z1 = D1
    z2 = D1 + D2

    idx[z < z1] = 1                                    # upper epidermis
    idx[(z >= z1) & (z < z2)] = 2                      # lower epidermis (bg)
    idx[z >= z2] = 4                                   # dermis

    # stamp patches into layer 2 only (full d2 thickness)
    layer2 = (z >= z1) & (z < z2)
    patch3d = np.broadcast_to(patch_mask, z.shape)     # (nz, ny, nx)
    idx[layer2 & patch3d] = 3

    return voxels, idx


# ===========================================================================
# 3.  DAYLIGHT (CIE D65) -> sRGB colour conversion
#     Tabulated CIE 1931 2-deg CMFs and D65 SPD, 400-700 nm @ 10 nm.
# ===========================================================================
_CIE_WL = np.arange(400, 701, 10, dtype=float)
_XBAR = np.array([0.01431,0.04351,0.13438,0.2839,0.34828,0.3362,0.2908,0.19536,
    0.09564,0.03201,0.0049,0.0093,0.06327,0.1655,0.2904,0.43345,0.5945,0.7621,
    0.9163,1.0263,1.0622,1.0026,0.85445,0.6424,0.4479,0.2835,0.1649,0.0874,
    0.04677,0.0227,0.011359])
_YBAR = np.array([0.000396,0.00121,0.004,0.0116,0.023,0.038,0.06,0.09098,0.13902,
    0.20802,0.323,0.503,0.71,0.862,0.954,0.99495,0.995,0.952,0.87,0.757,0.631,
    0.503,0.381,0.265,0.175,0.107,0.061,0.032,0.017,0.00821,0.004102])
_ZBAR = np.array([0.06785,0.2074,0.6456,1.3856,1.74706,1.77211,1.6692,1.28764,
    0.81295,0.46518,0.272,0.1582,0.07825,0.04216,0.0203,0.00875,0.0039,0.0021,
    0.00165,0.0011,0.0008,0.00034,0.00019,5e-05,2e-05,0.0,0.0,0.0,0.0,0.0,0.0])
_D65 = np.array([82.7549,91.486,93.4318,86.6823,104.865,117.008,117.812,114.861,
    115.923,108.811,109.354,107.802,104.79,107.689,104.405,104.046,100.0,
    96.3342,95.788,88.6856,90.0062,89.5991,87.6987,83.2886,83.6992,80.0268,
    80.2146,82.2778,78.2842,69.7213,71.6091])


def _resample_cie(wavelengths_nm):
    xb = np.interp(wavelengths_nm, _CIE_WL, _XBAR)
    yb = np.interp(wavelengths_nm, _CIE_WL, _YBAR)
    zb = np.interp(wavelengths_nm, _CIE_WL, _ZBAR)
    d65 = np.interp(wavelengths_nm, _CIE_WL, _D65)
    return xb, yb, zb, d65


def reflectance_cube_to_srgb(reflectance, wavelengths_nm):
    """
    reflectance : (n_wl, ny, nx) diffuse reflectance under unit illumination.
    Returns an (ny, nx, 3) sRGB image [0..1] as seen under D65 daylight.
    """
    xb, yb, zb, d65 = _resample_cie(wavelengths_nm)
    dlam = np.gradient(wavelengths_nm)

    # normalisation so that a perfect white diffuser (R=1) maps to Y=1
    k = 1.0 / np.sum(d65 * yb * dlam)
    w = (d65 * dlam)[:, None, None]                    # illuminant weight

    X = k * np.sum(w * xb[:, None, None] * reflectance, axis=0)
    Y = k * np.sum(w * yb[:, None, None] * reflectance, axis=0)
    Z = k * np.sum(w * zb[:, None, None] * reflectance, axis=0)

    # XYZ (D65) -> linear sRGB
    M = np.array([[ 3.2406, -1.5372, -0.4986],
                  [-0.9689,  1.8758,  0.0415],
                  [ 0.0557, -0.2040,  1.0570]])
    XYZ = np.stack([X, Y, Z], axis=-1)
    rgb_lin = XYZ @ M.T
    rgb_lin = np.clip(rgb_lin, 0.0, None)

    # linear -> sRGB gamma
    a = 0.055
    srgb = np.where(rgb_lin <= 0.0031308,
                    12.92 * rgb_lin,
                    (1 + a) * np.power(rgb_lin, 1 / 2.4) - a)
    return np.clip(srgb, 0.0, 1.0)


# ===========================================================================
# 4.  MONTE CARLO OVER THE VISIBLE SPECTRUM
# ===========================================================================
def run_spectral_mc(voxels, material_index, xaxis, yaxis, zaxis,
                    wavelengths_nm, lib, cl_device, nphotons=NPHOTONS):
    """
    For every wavelength: assign materials, flood-illuminate the surface with a
    uniform collimated beam, and record the spatially-resolved diffuse
    reflectance R(x, y) at the top surface with a Cartesian detector.
    Returns reflectance cube (n_wl, ny, nx).
    """
    # top-surface Cartesian detector matched to the lateral voxel grid
    top = mc.mcdetector.Cartesian(xaxis=xaxis, yaxis=yaxis)
    detectors = mc.mcdetector.Detectors(top=top)

    # uniform flood: a collimated top-hat beam covering the whole surface
    diameter = float(np.hypot(DX, DY))                 # covers the square field
    source = mc.mcsource.UniformBeam(
        diameter=diameter,
        position=(0.0, 0.0, 0.0),
        direction=(0.0, 0.0, 1.0),
    )

    ny, nx = yaxis.n, xaxis.n
    cube = np.zeros((wavelengths_nm.size, ny, nx), dtype=float)

    for i, wl in enumerate(wavelengths_nm):
        props = layer_optical_properties(wl, lib)

        materials = mc.mcmaterial.Materials([
            mc.mcmaterial.Material(n=N_AIR, mua=0.0, mus=0.0,
                                   pf=mc.mcpf.Hg(1.0)),                 # 0 air
            mc.mcmaterial.Material(n=N_TISSUE, **props["epidermis"],
                                   pf=mc.mcpf.Hg(G)),                   # 1
            mc.mcmaterial.Material(n=N_TISSUE, **props["lower_bg"],
                                   pf=mc.mcpf.Hg(G)),                   # 2
            mc.mcmaterial.Material(n=N_TISSUE, **props["patch"],
                                   pf=mc.mcpf.Hg(G)),                   # 3
            mc.mcmaterial.Material(n=N_TISSUE, **props["dermis"],
                                   pf=mc.mcpf.Hg(G)),                   # 4
        ])

        mc_obj = mc.Mc(voxels=voxels, materials=materials,
                       detectors=detectors, source=source,
                       cl_devices=cl_device)
        mc_obj.voxels.material[:] = material_index

        det = mc_obj.run(nphotons, verbose=False)[2]
        cube[i] = det.top.reflectance

        print(f"  {i + 1:2d}/{wavelengths_nm.size}  {wl:5.0f} nm  "
              f"mua_epi={props['epidermis']['mua']/100:7.3f}  "
              f"mua_patch={props['patch']['mua']/100:8.3f}  "
              f"mua_derm={props['dermis']['mua']/100:7.3f} cm^-1")

    return cube


# ===========================================================================
# 5.  VISUALISATION
# ===========================================================================
def plot_patch_xy(patch_mask, polygons, xaxis, yaxis, path):
    """2D x-y cross-section of the melanin patches (layer 2)."""
    ext = [-DX / 2 * 1e3, DX / 2 * 1e3, -DY / 2 * 1e3, DY / 2 * 1e3]
    fig, ax = plt.subplots(figsize=(6, 6), dpi=130)
    ax.imshow(patch_mask, extent=ext, origin="lower",
              cmap="Greys", alpha=0.85)
    for poly in polygons:
        pc = np.vstack([poly, poly[0]])
        ax.plot(pc[:, 0] * 1e3, pc[:, 1] * 1e3, "-", color="saddlebrown", lw=1.4)
    ax.set_title("Melanin patches — x-y cross-section (lower epidermis, layer 2)")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_vertical_sections(material_index, xaxis, yaxis, zaxis, path):
    """Vertical x-z and y-z sections showing the three layers + patches."""
    nz, ny, nx = material_index.shape
    cmap = plt.matplotlib.colors.ListedColormap(
        ["#ffffff", "#ffd9b3", "#ffcc99", "#5b3a1a", "#ff9999"])
    norm = plt.matplotlib.colors.BoundaryNorm(np.arange(-0.5, 5.5, 1), cmap.N)

    fig, axes = plt.subplots(2, 1, figsize=(7, 6), dpi=130)
    ext_xz = [-DX/2*1e3, DX/2*1e3, DZ*1e3, 0]
    axes[0].imshow(material_index[:, ny // 2, :], extent=ext_xz,
                   aspect="auto", cmap=cmap, norm=norm, origin="upper")
    axes[0].set_title("x-z section (y = 0)")
    axes[0].set_xlabel("x (mm)"); axes[0].set_ylabel("depth z (mm)")

    ext_yz = [-DY/2*1e3, DY/2*1e3, DZ*1e3, 0]
    axes[1].imshow(material_index[:, :, nx // 2], extent=ext_yz,
                   aspect="auto", cmap=cmap, norm=norm, origin="upper")
    axes[1].set_title("y-z section (x = 0)")
    axes[1].set_xlabel("y (mm)"); axes[1].set_ylabel("depth z (mm)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_daylight_rgb(srgb, path):
    ext = [-DX / 2 * 1e3, DX / 2 * 1e3, -DY / 2 * 1e3, DY / 2 * 1e3]
    fig, ax = plt.subplots(figsize=(6, 6), dpi=130)
    ax.imshow(srgb, extent=ext, origin="lower")
    ax.set_title("Skin surface under daylight (D65) — top x-y view")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ===========================================================================
# 6.  MAIN
# ===========================================================================
def main():
    print("Loading spectral library:", SPECTRAL_LIB)
    lib = load_spectral_library()

    print("Building voxel geometry and melanin patches ...")
    rng = np.random.default_rng(RNG_SEED)
    xaxis, yaxis, zaxis = build_axes()
    patch_mask, polygons = melanin_patch_mask(xaxis, yaxis, rng)
    voxels, material_index = build_material_index(xaxis, yaxis, zaxis, patch_mask)
    print(f"  grid (nz, ny, nx) = {material_index.shape}, "
          f"patch coverage = {100 * patch_mask.mean():.1f}% of the surface")

    # geometry figures (do not need a GPU)
    plot_patch_xy(patch_mask, polygons, xaxis, yaxis,
                  os.path.join(HERE, "melanin_patches_xy.png"))
    plot_vertical_sections(material_index, xaxis, yaxis, zaxis,
                           os.path.join(HERE, "phantom_cross_sections.png"))
    print("  saved melanin_patches_xy.png and phantom_cross_sections.png")

    # select the OpenCL device
    cl_device = clinfo.gpu(platform=CL_PLATFORM)
    print("OpenCL device:", cl_device)

    print("Running spectral Monte Carlo (%d wavelengths) ..."
          % WAVELENGTHS_NM.size)
    cube = run_spectral_mc(voxels, material_index, xaxis, yaxis, zaxis,
                           WAVELENGTHS_NM, lib, cl_device, NPHOTONS)

    print("Rendering daylight (D65) sRGB surface ...")
    srgb = reflectance_cube_to_srgb(cube, WAVELENGTHS_NM)
    plot_daylight_rgb(srgb, os.path.join(HERE, "skin_daylight_rgb.png"))

    np.savez_compressed(
        os.path.join(HERE, "skin_3d_melanin_daylight.npz"),
        reflectance_cube=cube,
        wavelengths_nm=WAVELENGTHS_NM,
        srgb=srgb,
        patch_mask=patch_mask,
        material_index=material_index,
        x_mm=xaxis.centers * 1e3,
        y_mm=yaxis.centers * 1e3,
        z_mm=zaxis.centers * 1e3,
    )
    print("Saved skin_daylight_rgb.png and skin_3d_melanin_daylight.npz")


if __name__ == "__main__":
    main()
