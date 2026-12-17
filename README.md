# Deep learning of grain-boundary dislocations from Nye-tensor maps

Code, trained networks and DXA labels for:

Y. F. Woguem, V. Taupin, J. Guénolé, *From detection to identification: deep learning of
dislocations and their Burgers vectors at FCC grain boundaries from Nye-tensor maps* (submitted).

A U-Net reads a map of the Nye dislocation-density tensor of a symmetric tilt grain boundary and
returns, for each dislocation, its position, its family (7 Burgers-vector families) and its Burgers vector.

## Contents

| Folder | Content |
|---|---|
| `scripts/` | all steps of the study (Nye maps, DXA labels, training tiles, training, evaluation, simple methods, noise, resolution, energies, figures) |
| `modeles/` | trained networks: `unet_c9_g0/1/2.pt` (the ensemble of the paper, 9 Nye components), `unet_c3_g0.pt` (only α_i3), `unet_c9_sanspaires_g0.pt` (without synthetic close pairs); `meta.json` (fixed normalisation scale s = 0.06409 Å⁻¹) |
| `etiquettes/` | `etiquettes.csv`: DXA labels (position, family, Burgers vector, reliability) of the 136 boundaries |

## Data

The atomistic structures are those of the database of Tschopp et al.
(M. A. Tschopp, S. P. Coleman, D. L. McDowell, *Integrating Materials and Manufacturing Innovation* 4, 11 (2015)).
They are not redistributed here. Place them as

    <BASE>/GB_data/lammps15May2015_Cu/lammps15May2015_Cu/
    <BASE>/GB_data/lammps15May2015_Al/lammps15May2015_Al/

## Installation and paths

Python 3 with numpy, scipy, matplotlib, torch, atomman and ovito (DXA, CNA and PTM).
The scripts expect the layout

    <BASE>/revision_article1/            all scripts of scripts/
    <BASE>/revision_article1/modeles/    the networks and meta.json
    <BASE>/revision_article1/inventaire_dxa_v2/etiquettes.csv

Set `export REV1_BASE=<BASE>`, and edit the line `BASE = ...` at the top of `nye_tschopp.py`
and `inventaire_dxa_v2.py`.

## Order of the steps

Each script describes its options and outputs in its first lines. Run them from `<BASE>/revision_article1/`:

1. `nye_tschopp.py`: Nye-tensor maps of the 136 boundaries
2. `inventaire_dxa_v2.py`: DXA labels
3. `jeu_entrainement.py`: templates, validation tiles, fixed scale
4. `entrainement.py`: training (three seeds, and the two variants)
5. `evaluation.py`: scores of the network and of the simple methods, with noise
6. `reglage_methodes_simples.py`, `reglage_unique.py`: tuning of the simple methods
7. `resolution.py`, `pr_et_tirages.py`: resolution test, precision–recall curves, noise draws
8. `energie_atomes.py`: atomic energies (EAM)
9. `analyse_grands_angles.py`: reference-free reliability indicators
10. `physique.py`, `figures_article.py`, `vues_atomiques.py`: physical analysis, figures and tables

All random seeds are fixed.
