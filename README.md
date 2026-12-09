# magnetic-lpge-tmd

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/made%20with-Jupyter-orange.svg)](https://jupyter.org/)
[![Paper: in preparation](https://img.shields.io/badge/paper-in%20preparation-lightgrey.svg)](#citing)

Code for "Magnetic activation of the injection current in the linear photogalvanic effect of monolayer transition-metal dichalcogenides" by Abir Mehta and Jyesta Adhidewata (in preparation; the arXiv link follows when the preprint is out).

Under linearly polarized light, a monolayer of MoS2, MoSe2, WS2 or WSe2 has no injection current, because the currents from the two valleys $K$ and $K'$ cancel. A magnetic field perpendicular to the layer shifts the absorption edges of the two valleys in opposite directions, which leaves a net current. These notebooks compute this current for the A transition (top valence band to lowest conduction band at $K$ and $K'$). The exact calculation uses 22-orbital Wannier models of the four materials with the field included through Peierls phases, on ribbons (strips open at two edges) near the gap and on magnetic supercells over the whole Brillouin zone. It is compared with a two-band model of the band edge. Each notebook reproduces one or two figures of the paper.

## Main result

![Field dependence of the injection current](docs/images/fig_field.png)

Fig. 6 of the paper. (a) The field coefficient $\chi$ of the injection rate at a photon energy 10 meV above the gap, from 0 to 60 T. (b) and (c) The steady currents $j^x$ and $j^y$ that it drives for 1 mW of light focused to 1 μm².

The injection rate in a field, Eq. (5) of the paper:

```math
S^{x;xx}=\sum_{c,v}\left[\mathrm{Re}\,K_{cv}\,\delta_\nu(\hbar\omega-\varepsilon_{cv})+\mathrm{Im}\,K_{cv}\,\mathcal{D}_\nu(\hbar\omega-\varepsilon_{cv})\right],
```

```math
K_{cv}=\mathrm{Tr}\left[P_c\,\hat{v}^{x}\,\Pi_c\,\hat{x}\,P_v\,\hat{x}\right]-\mathrm{Tr}\left[P_c\,\hat{x}\,\Pi_v\,\hat{v}^{x}\,P_v\,\hat{x}\right].
```

$`P_n=|n\rangle\langle n|`$ projects onto the exact level $`n`$ of $`H_B`$; $`\Pi_c`$ and $`\Pi_v`$ project onto the sheets containing $`c`$ and $`v`$; $`\delta_\nu`$ and $`\mathcal{D}_\nu`$ are the Lorentzian and its dispersive partner. Panel (a) plots $`\chi=\eta^{x;xx}/B`$.

## Repository layout

```
magnetic-lpge-tmd/
├── notebooks/
│   ├── engine.ipynb              functions used by all the other notebooks
│   ├── bands.ipynb               Figs. 2 and 3
│   ├── spectrum.ipynb            Fig. 4
│   ├── band_edge.ipynb           Table II and Fig. 5
│   ├── field_dependence.ipynb    Fig. 6
│   ├── two_band_valleys.ipynb    Fig. 8
│   ├── paperstyle.py             figure style of the paper
│   └── sketch.py                 drawing of Fig. 2
├── paper/                        live copy of the paper: LaTeX source, figures and PDF
├── models/                       Wannier models, one file per material
├── data/                         saved results of the long runs (see data/README.md)
├── figures/                      written by the notebooks (PDF and PNG), not in git
├── docs/images/                  image used in this README
├── .github/workflows/ci.yml      runs the notebooks on the saved data
├── environment.yml
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

`paper/` is a copy of the current draft of the paper (`main.tex`, `sections/`, `figures/`, `references.bib`) with its compiled `main.pdf`; it is updated as the draft changes. Build it with `latexmk -pdf main.tex` in `paper/` (REVTeX 4-2).

Figs. 1 and 7 of the paper are drawings of the lattice and of the ribbon geometry and are not made here.

## Installation

Python 3.11 or newer with numpy, scipy, matplotlib and Jupyter. With pip:

```bash
git clone https://github.com/abirpogo421-spec/magnetic-lpge-tmd.git
cd magnetic-lpge-tmd
pip install -r requirements.txt
```

or with conda, `conda env create -f environment.yml` and `conda activate magnetic-lpge-tmd`.

## Usage

Open Jupyter in the `notebooks/` folder and run a notebook from top to bottom:

```bash
cd notebooks
jupyter lab
```

Each notebook loads `engine.ipynb` by itself and can be run on its own, in any order. Figures are written to `figures/`.

| notebook | makes | time with the saved data | time from scratch |
|---|---|---|---|
| `bands.ipynb` | Fig. 2 (sketch), Fig. 3 (bands of MoS2) | seconds | seconds |
| `spectrum.ipynb` | Fig. 4, $\chi$ against photon energy | under a minute | magnetic cells at 30 and 50 T: 1 to 3 h for each of the two mirror blocks, about 16 GB of memory; ribbons at 10, 30 and 50 T: minutes to hours |
| `band_edge.ipynb` | Table II, Fig. 5, $\chi$ near the gap | under a minute | about 35 min per material |
| `field_dependence.ipynb` | Fig. 6, field dependence up to 60 T | under a minute | several hours per material |
| `two_band_valleys.ipynb` | Fig. 8, the two valleys of the two-band model | seconds | seconds |

The five figure notebooks together take about 2 minutes with the saved data. The same run is done by the GitHub Actions test in `.github/workflows/ci.yml` on every push.

## Data

`models/<MAT>.npz` holds the Wannier model of one material (`<MAT>` is `MoS2`, `MoSe2`, `WS2` or `WSe2`): hoppings, position matrix, orbital centers and the on-site Zeeman term, split into two mirror blocks of 11 orbitals. App. A of the paper explains how the models were constructed from first-principles bands. The keys end in 0 or 1 for the block (`t0`, `rx0`, `ry0`, `M0`, `tau0`, `Z0`, `R0`, and the lattice constant `a`); `load_model` in `engine.ipynb` renames them, with `M` becoming `t_field`.

`data/` holds the results of the long runs (ribbons, magnetic cells and the field scans), with the settings in the file names. A notebook loads a file if it exists and recomputes it if it is missing; delete a file to rerun that calculation. [`data/README.md`](data/README.md) lists every file and its arrays. `models/` is about 21 MB and `data/` about 13 MB.

## Notation

| symbol | meaning | unit |
|---|---|---|
| $\eta$ | injection coefficient, the current grows at the rate $\eta E^2$ (Eq. (4)) | $10^{-4}$ A m V⁻² s⁻¹ |
| $\chi$ | $\eta/B$ | $10^{-4}$ A m V⁻² s⁻¹ T⁻¹ |
| $B$ | magnetic field, out of the layer | T |
| $E_g$ | gap of the A transition at $K$ | eV |
| $\nu$ | broadening of each transition | eV |
| $g_A$ | $g$-factor of the A transition | |
| `b_P` | $eBa^2/\hbar$, the field in the Peierls phases | |
| `a_lat` | lattice constant $a$ | Å |

Inside the code energies are in eV, lengths in units of $a$, and $\hbar=e=1$. The $x$ axis is along a metal-metal bond.

## Citing

If you use this code, please cite the paper (also in [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{mehta2026magnetic,
  author = {Mehta, Abir and Adhidewata, Jyesta},
  title  = {Magnetic activation of the injection current in the linear photogalvanic effect of monolayer transition-metal dichalcogenides},
  year   = {2026},
  note   = {in preparation}
}
```

## Questions

Please open an issue on GitHub for questions or problems with the code.

## License

MIT, see [LICENSE](LICENSE).
