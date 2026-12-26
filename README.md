# How pigmented skin looks in daylight

Simulate the picture of a small area of skin with irregular melanin patches under daylight.

![Output of the example](example.png)

## Background

Real pigmentation is uneven, so a layer model is not enough. The skin is divided into small boxes (voxels), each with its own absorption. Photons are followed with the delta-tracking method, which does not stop at every box. The simulation is repeated for wavelengths from 400 to 700 nm and the reflected light is turned into screen colours with the CIE 1931 observer and D65 daylight.

## Requirements

Python 3.9 or newer with NumPy (tested with Python 3.12.10, NumPy 2.5.5 and SciPy 1.18.1). Matplotlib is needed only for the figure.

## How to run

1. Download this repository and open a terminal in it.
2. Type:

```
pip install numpy matplotlib
python test_tool.py      # checks the installation, prints PASS
python run_example.py    # runs the example and draws the figure
```

## Files

| File | Content |
|---|---|
| `daylight.py` | Colour under daylight (CIE 1931 observer, illuminant D65). |
| `skin_phantom.py` | Voxel model of skin: epidermis with random melanin patches above a dermis with blood. |
| `voxel_mc.py` | Monte Carlo image of skin whose pigment varies from place to place (NumPy only). |
| `run_example.py` | Example that draws the figure above |
| `test_tool.py` | Checks; prints PASS |
| `haemoglobin.csv` | Absorption of blood and water (published table) |
| `original/` | Original scripts, for reference |

`original/pyxopto_skin_3d_melanin_daylight.py` is the earlier GPU version. It needs PyXOpto and an OpenCL device; it was not run for this release.

## Functions: inputs and outputs

```text
to_srgb(cube)
    sRGB image (ny, nx, 3) of a reflectance cube (wavelength, ny, nx) on the grid WL.

melanin_patches(ny, nx, size, count=8, r_min=0.25, r_max=0.7, irregularity=0.45, seed=7)
    Boolean map (ny, nx) of random star-shaped patches on a square of side `size` (mm).

absorption(wl, mask, dz=0.025, depth=1.1, melanin=0.2, blood=0.01, saturation=0.75)
    Voxel absorption (1/mm) at wl (nm): 50 um clear epidermis, 50 um with patches, dermis.

reduced_scattering(wl)
    Average skin (1/mm): 4.6*(wl/500 nm)^-1.421.

simulate(mua, voxel, mus, g=0.8, n=1.34, photons=40000, seed=0, w_min=0.001)
    Diffuse reflectance image under uniform, perpendicular light.

    mua    absorption (1/mm), array (nz, ny, nx); z = 0 is the surface
    voxel  voxel size (dz, dy, dx) in mm; mus scattering (1/mm), the same everywhere
    Returns R(ny, nx): reflected fraction of the light falling on each pixel (without the
    mirror reflection), and a dict with the overall Rd, T, A, specular (they sum to 1).
    The block repeats sideways; light leaving the bottom is lost. Delta tracking is used, so
    photons need not stop at voxel faces.
```

## Checks

`test_tool.py` checks: Reflection and transmission of a slab against published values (van de Hulst 1980), Beer-Lambert law through two layers, conservation of energy, darker pigmented half, and white staying white.

## Limits

Scattering is the same everywhere for one wavelength; light arrives perpendicular; the block repeats sideways. More photons give less grainy pictures. `haemoglobin.csv` holds the published absorption table of whole blood and water compiled by S. Prahl and S. L. Jacques (omlc.org); please keep this credit.

## Origin

- Author: G. Alagappan
- Original codes: 2026-07-27 to 2026-07-29
- Rewritten, documented and tested as a stand-alone tool in December 2026.

## Authors and dates

Author: G. Alagappan. Original codes 2026-07-27 to 2026-07-29; rewritten or packaged in December 2026.

## Please cite

No paper was found that describes exactly this code. If you use it, please cite this repository and, where it fits, the related work:

- Z. Y. Xu, S. A. Low, R. Anjana, M. Olivo, and G. Alagappan, "In-silico models of Skin – A Review", Nature Computational Science (to be submitted).

## Licence

No licence has been chosen yet. Please ask the author before you reuse or redistribute this code. The script in `original/` uses PyXOpto (Laboratory of Imaging Technologies, University of Ljubljana), which is under GPL-3.0; it is not included here.
