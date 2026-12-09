# Data

Saved results of the long runs. The notebooks load a file if it is here and recompute it if it is missing, so deleting a file reruns that calculation. `<MAT>` is `MoS2`, `MoSe2`, `WS2` or `WSe2`. All files are NumPy `.npz` archives, about 13 MB in total.

## Ribbons: `ribbon_<MAT>_<B>T_top<E>.npz`

Made by `spectrum.ipynb` (10, 30, 50 T, window 0.6 eV for Mo and 0.8 eV for W, Fig. 4) and `band_edge.ipynb` (5 T, window 0.3 eV, Fig. 5).

| array | |
|---|---|
| `eps_grid` | transition energies, in eV, steps of 0.02 meV |
| `K_eps` | injection kernel of Eq. (5) on `eps_grid`, the part odd in $B$ divided by $B$ (code units) |
| `B` | field, in T |
| `E_top` | top of the energy window above $E_g$, in eV |
| `R_k` | k-space radius of the ribbon, in units of $1/a$ |

## Magnetic cells: `cell_<MAT>_<B>T.npz`

Made by `spectrum.ipynb` at 30 and 50 T (Fig. 4).

| array | |
|---|---|
| `eps_grid` | transition energies from 0 to 12 eV, steps of 0.25 meV |
| `K_eps` | injection kernel on `eps_grid`, divided by $B$ (code units) |
| `B` | field with flux exactly $1/q$ per unit cell, in T |
| `q` | number of rows of the magnetic cell |

`spectrum(eps_grid, K_eps, hw, nu)` in `engine.ipynb`, times `1e4 * eta_SI(a_lat)`, turns `K_eps` of a ribbon or a cell into $\chi$ in $10^{-4}$ A m V⁻² s⁻¹ T⁻¹ at any photon energy `hw` and broadening `nu`.

## Field scans: `field_exact_<MAT>_nu5meV_at10meV_top300meV.npz`

Made by `field_dependence.ipynb` (Fig. 6). Exact ribbons with broadening 5 meV, photon energy $E_g+10$ meV, window 0.3 eV.

| array | |
|---|---|
| `B` | fields, 1 to 60 T |
| `chi` | $\chi$ at each field, in $10^{-4}$ A m V⁻² s⁻¹ T⁻¹ |

## Two-band model: `field_two_band_<MAT>_nu5meV_at10meV_cut300meV_241fields.npz`

Made by `field_dependence.ipynb` (Fig. 6). Same broadening and photon energy, smooth cut at $E_g+0.3$ eV.

| array | |
|---|---|
| `B` | 241 fields, 0 to 60 T |
| `eta_e`, `eta_h` | electron and hole parts of $\eta$, in $10^{-4}$ A m V⁻² s⁻¹ |
