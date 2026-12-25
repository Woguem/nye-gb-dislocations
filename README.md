<p align="center">
  <img src="docs/banner.svg" alt="Reading grain-boundary dislocations from Nye-tensor maps" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/F1-0.85-2ea44f?style=for-the-badge" alt="F1 0.85">
  <img src="https://img.shields.io/badge/correct%20family-90%25-0e7c86?style=for-the-badge" alt="90% correct families">
  <img src="https://img.shields.io/badge/Burgers%20error-0.15%20%C3%85-ef476f?style=for-the-badge" alt="Burgers-vector error 0.15 Å">
  <br>
  <img src="https://img.shields.io/badge/python-3-3776AB?logo=python&logoColor=white" alt="Python 3">
  <img src="https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/OVITO-DXA-1b998b" alt="OVITO DXA">
  <img src="https://img.shields.io/badge/metals-Cu%20%7C%20Al-b87333" alt="Cu and Al">
  <img src="https://img.shields.io/badge/tilt%20axes-%5B001%5D%20%7C%20%5B110%5D%20%7C%20%5B111%5D-6f42c1" alt="tilt axes">
</p>

<p align="center">
  <b>Code, trained networks and DXA labels</b> for<br>
  <i>From detection to identification: deep learning of dislocations and their Burgers vectors<br>
  at FCC grain boundaries from Nye-tensor maps</i><br>
  Yen Fred Woguem · Vincent Taupin · Julien Guénolé<br>
  <sub>LEM3, Université de Lorraine, CNRS, Arts et Métiers, Metz · SIMaP, Université Grenoble Alpes</sub>
</p>

---

## ✨ In one sentence

A U-Net reads a map of the **Nye dislocation-density tensor** of a grain boundary and returns, for **every dislocation**, its **position**, its **family** among seven Burgers-vector families and its **Burgers vector**, without atoms, and therefore applicable to measured distortion maps.

> [!TIP]
> **Why it matters.** Atomistic tools such as DXA need atomic positions. Experiments (HR-EBSD, geometric phase analysis, 4D-STEM, dark-field X-ray microscopy) only give lattice-distortion maps. This network bridges the two.

---

## 📊 Key results

<table align="center">
<tr><th></th><th>Network</th><th>Simple methods</th></tr>
<tr><td colspan="3"><i>Detection</i></td></tr>
<tr><td><b>F1</b>, 53 unseen boundaries, 157 dislocations</td><td align="center"><b>0.852</b></td><td align="center">0.769 <sup>a</sup></td></tr>
<tr><td><b>Recall / precision</b>, same boundaries</td><td align="center"><b>0.97 / 0.76</b></td><td align="center">0.78 / 0.75 <sup>a</sup></td></tr>
<tr><td><b>Average precision</b>, [110] boundaries (dissociated cores)</td><td align="center"><b>0.84</b></td><td align="center">0.37 <sup>a</sup></td></tr>
<tr><td><b>F1</b> at 3 Å resolution</td><td align="center"><b>0.86</b></td><td align="center">0.78 <sup>a</sup></td></tr>
<tr><td><b>Median position error</b></td><td align="center"><b>0.23 Å</b></td><td align="center">–</td></tr>
<tr><td colspan="3"><i>Identification of the detected dislocations</i></td></tr>
<tr><td><b>Correct family</b>, clean maps</td><td align="center"><b>90 %</b></td><td align="center">84 % <sup>b</sup></td></tr>
<tr><td><b>Correct sign of the Burgers vector</b>, clean maps</td><td align="center"><b>95 %</b></td><td align="center">–</td></tr>
<tr><td><b>Burgers-vector error</b> |Δb|, clean maps</td><td align="center">0.15 Å<br><sub>≈ 5 % of a perfect ½⟨110⟩ vector</sub></td><td align="center"><b>0.05 Å</b> <sup>b</sup></td></tr>
<tr><td><b>Burgers-vector error</b> |Δb|, 50 % correlated noise</td><td align="center"><b>0.21 Å</b></td><td align="center">1.6 Å <sup>b</sup></td></tr>
<tr><td><b>Correct family</b>, 50 % correlated noise</td><td align="center"><b>79 %</b></td><td align="center">18 % <sup>b</sup></td></tr>
</table>

<p align="center"><sub><sup>a</sup> Best of two peak finders (local maxima, connected regions), which give positions only. <sup>b</sup> Local maxima + integral of the Nye tensor over the Voronoi cell of each detection (Stokes), which gives the Burgers vector and the family. |Δb| is the median distance between the predicted and the DXA Burgers vector of the correctly detected dislocations. All simple methods are tuned on the same templates and with a single setting, as the network. On clean maps the integral is the most accurate for b; the network is the most robust as soon as noise or close cores appear.</sub></p>

> [!NOTE]
> **Physically meaningful, not only close to the labels.** The predicted spacings follow the **Frank–Bilby** construction for most [001] boundaries (two dense Cu arrays near 45° fail), but not for many [110] boundaries; the predicted Burgers vector switches by itself from *a*⟨100⟩ to ½⟨110⟩ at 45° in [001] boundaries; and, for the [001] boundaries that are described correctly, the energy per predicted dislocation scales as **ln(D/b)** with nearly the same slope as the reference dislocations. Most of the additional detections are in [110] boundaries.

---

## 🧭 Pipeline

```mermaid
flowchart LR
    A[("🧊 Atomistic GBs<br/>Tschopp et al. 2015<br/>136 boundaries")]:::data --> B["nye_tschopp.py<br/>Nye tensor α on 0.5 Å grid"]:::step
    A --> C["inventaire_dxa_v2.py<br/>DXA labels · 7 families"]:::step
    B --> D["jeu_entrainement.py<br/>15 templates · exact augmentations"]:::step
    C --> D
    D --> E["entrainement.py<br/>U-Net · ensemble of 3"]:::model
    E --> F["evaluation.py · resolution.py<br/>pr_et_tirages.py"]:::eval
    G["reglage_methodes_simples.py<br/>reglage_unique.py"]:::eval --> F
    A --> H["energie_atomes.py<br/>EAM atomic energies"]:::step
    F --> I["analyse_grands_angles.py<br/>physique.py"]:::phys
    H --> I
    I --> J["figures_article.py<br/>vues_atomiques.py"]:::out

    classDef data fill:#0b1d36,stroke:#8fd3ff,color:#ffffff
    classDef step fill:#0f3b66,stroke:#8fd3ff,color:#ffffff
    classDef model fill:#ef476f,stroke:#ffd166,color:#ffffff
    classDef eval fill:#0e7c86,stroke:#06d6a0,color:#ffffff
    classDef phys fill:#6f42c1,stroke:#d0b3ff,color:#ffffff
    classDef out fill:#ffd166,stroke:#b8860b,color:#0b1d36
```

---

## 📁 Repository

| Folder | Content |
|:--|:--|
| 📜 [`scripts/`](scripts) | every step of the study: Nye maps, DXA labels, training tiles, training, evaluation, simple methods, noise, resolution, energies, figures, and the Nye map computed from an experimental HAADF-STEM image |
| 🧠 [`modeles/`](modeles) | `unet_c9_g0/1/2.pt`: the **ensemble** of the paper (9 Nye components) · `unet_c3_g0.pt`: only α<sub>i3</sub> · `unet_c9_sanspaires_g0.pt`: without synthetic close pairs · `meta.json`: fixed scale *s* = 0.11316 Å⁻¹ |
| 🏷️ [`etiquettes/`](etiquettes) | `etiquettes.csv`: DXA labels (position, family, Burgers vector, reliability) of the 136 boundaries |
| 🗺️ [`maps/`](maps) | Nye map, DXA labels and predictions of the **77 boundaries with DXA lines**, one PDF per boundary, named after the metal, the tilt axis and the boundary number (`Cu_stgb001_5.pdf`: boundary 5 of the Cu [001] series) |
| 📄 [`repository_document.pdf`](repository_document.pdf) | the same maps in one file, additional schematics of the training tiles and the list of the verification tests |

---

## ⚙️ Installation

```bash
conda create -n nye_gb python=3.11
conda activate nye_gb
pip install numpy scipy matplotlib torch atomman ovito
pip install hyperspy atomap        # only for the test on an experimental image (nye_image.py)
```

<details>
<summary><b>📂 Folder layout and paths</b> (click to expand)</summary>

<br>

The scripts expect the following layout:

```text
<BASE>/
├── GB_data/                                  # Tschopp et al. database (not redistributed)
│   ├── lammps15May2015_Cu/lammps15May2015_Cu/
│   └── lammps15May2015_Al/lammps15May2015_Al/
└── revision_article1/                        # all files of scripts/
    ├── modeles/                              # files of modeles/
    └── inventaire_dxa_v2/etiquettes.csv      # file of etiquettes/
```

Then:

```bash
export REV1_BASE=<BASE>
```

and edit the line `BASE = ...` at the top of `nye_tschopp.py` and `inventaire_dxa_v2.py`.

</details>

<details>
<summary><b>🔁 Reproduce the paper, step by step</b> (click to expand)</summary>

<br>

Each script describes its options and outputs in its first lines. Run them from `<BASE>/revision_article1/`:

| # | Script | What it does |
|:-:|:--|:--|
| 1 | `nye_tschopp.py` | Nye-tensor maps of the 136 boundaries |
| 2 | `inventaire_dxa_v2.py` | DXA labels, one per dislocation, seven families |
| 3 | `jeu_entrainement.py` | 15 templates, validation tiles, fixed scale |
| 4 | `entrainement.py` | U-Net training: three seeds and two variants |
| 5 | `reglage_methodes_simples.py`, `reglage_unique.py` | tuning of the simple peak finders |
| 6 | `evaluation.py` | scores of all methods, clean and noisy maps |
| 7 | `resolution.py`, `pr_et_tirages.py` | coarser resolution, precision–recall, noise draws |
| 8 | `energie_atomes.py` | EAM energy of every atom |
| 9 | `analyse_grands_angles.py` | reference-free reliability indicators |
| 10 | `physique.py`, `figures_article.py`, `vues_atomiques.py` | Frank–Bilby analysis, figures and tables |
| 11 | `nye_image.py`, `figures_article.py --experimental` | test on an experimental image: atomic columns of a HAADF-STEM image → Nye map → network (Al Σ13b [111]) |
| 12 | `v_fonctions.py`, `v_miroir.py`, `verif_etape1.py`, `verif_etape2.py`, `verif_bande.py` | verification tests (list in `repository_document.pdf`) |

The HAADF-STEM image is not redistributed. It is available from Saood et al. at [doi:10.5281/zenodo.10491520](https://doi.org/10.5281/zenodo.10491520); `nye_image.py --test` checks the procedure on synthetic bicrystals without any image.

All random seeds are fixed. The networks of this version (`v4`) are trained with a heat map equal to 1 at the pixel closest to each core; the previous version is kept under the tag `v3`.

</details>

---

## 🗃️ Data

The relaxed atomistic structures come from the database of
**M. A. Tschopp, S. P. Coleman, D. L. McDowell**, *Symmetric and asymmetric tilt grain boundary structure and energy in Cu and Al (and transferability to other fcc metals)*, Integrating Materials and Manufacturing Innovation **4**, 11 (2015).
They are not redistributed here.

---

## 📝 Citation

If you use this code, the trained networks or the labels, please cite:

```bibtex
@article{woguem2026nye,
  title   = {From detection to identification: deep learning of dislocations and their
             Burgers vectors at FCC grain boundaries from Nye-tensor maps},
  author  = {Woguem, Yen Fred and Taupin, Vincent and Gu{\'e}nol{\'e}, Julien},
  year    = {2026},
  note    = {In preparation}
}
```

---

## 🙏 Acknowledgments

Funded by the **ANR** (project ANR-21-CE08-0001 ATOUUM) and by the **European Research Council** under the Horizon Europe programme (grant 101232388 AtomicPIE). Computing resources: **EXPLOR** centre (Université de Lorraine) and **GENCI** at TGCC.

<p align="center">
  <sub>Questions or issues: <a href="https://github.com/Woguem/nye-gb-dislocations/issues">open an issue</a> · yen.woguem@univ-lorraine.fr</sub>
</p>
