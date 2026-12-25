"""
Vérification (lecture seule) : l'énergie de joint gamma dépend-elle de la demi-largeur de la bande d'intégration ?
Hypothèse à tester : les 4 écarts Cu [110] (38,94°, 53,59°, 114,53°, 153,47°) viennent de cœurs dissociés qui
dépassent la bande de ±20 Å utilisée par energie_atomes.py.

Lit seulement : energie_atomes/*.npz (positions, dE par atome, y_gb, lx, lz), energie_atomes/energies_joints.csv
(valeurs de Tschopp) et l'en-tête des potentiels dans GB_data/ (rayon de coupure). N'écrit RIEN.
Usage (depuis revision_article1/) : python3 -u verif_bande.py | tee verif_bande.log
"""
import csv
import glob
import os

import numpy as np

REV = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(REV)
EN = os.path.join(REV, "energie_atomes")
POT = {"Cu": ("lammps15May2015_Cu", "Cu_mishin1.eam.alloy"), "Al": ("lammps15May2015_Al", "Al99.eam.alloy")}
BANDES = (10.0, 15.0, 20.0, 25.0, 30.0, 35.0)
EV_A2_TO_MJ_M2 = 16021.766
SUSPECTS = {("Cu", "stgb110", 6), ("Cu", "stgb110", 9), ("Cu", "stgb110", 20), ("Cu", "stgb110", 29)}


def rayon_coupure(metal):
    d, f = POT[metal]
    p = os.path.join(BASE, "GB_data", d, d, f)
    with open(p) as fh:
        lignes = fh.read().splitlines()
    return float(lignes[4].split()[4])


def main():
    ref = {}
    for r in csv.DictReader(open(os.path.join(EN, "energies_joints.csv"))):
        try:
            ref[(r["metal"], r["serie"], int(r["numero"]))] = (float(r["angle"]), float(r["gamma_tschopp"]))
        except (ValueError, KeyError):
            pass
    rc = {m: rayon_coupure(m) for m in POT}
    print("Rayons de coupure :", ", ".join(f"{m} {v:.3f} Å" for m, v in rc.items()))
    print("gamma / Tschopp selon la demi-largeur de bande (Å) ; « marge » = épaisseur disponible de chaque côté du joint\n")
    print(f"{'joint':22s} {'θ (°)':>7s} {'marge':>6s} " + " ".join(f"{b:>7.0f}" for b in BANDES))
    stats = {b: [] for b in BANDES}
    for p in sorted(glob.glob(os.path.join(EN, "*_stgb*_*.npz"))):
        m, s, n = os.path.basename(p)[:-4].split("_")
        key = (m, s, int(n))
        if key not in ref or not np.isfinite(ref[key][1]) or ref[key][1] <= 0:
            continue
        z = np.load(p)
        pos, dE, y_gb = z["pos"].astype(float), z["dE"].astype(float), float(z["y_gb"])
        y = pos[:, 1]
        surf = np.minimum(y - y.min(), y.max() - y)
        bulk = surf > 3 * rc[m]                                 # même définition que energie_atomes.py
        marge = min(y[bulk].max() - y_gb, y_gb - y[bulk].min())
        aire = float(z["lx"]) * float(z["lz"])
        q = []
        for b in BANDES:
            reg = bulk & (np.abs(y - y_gb) < b)
            g = dE[reg].sum() / aire * EV_A2_TO_MJ_M2
            r_ = g / ref[key][1] if b <= marge else np.nan     # bande plus large que la boîte : non calculé
            q.append(r_)
            stats[b].append(r_)
        if key in SUSPECTS or any(np.isfinite(v) and abs(v - 1) > 0.02 for v in q[2:3]):
            print(f"{m} {s} #{int(n):<3d}{'(suspect)' if key in SUSPECTS else '':10s} {ref[key][0]:7.2f} {marge:6.1f} "
                  + " ".join("     --" if not np.isfinite(v) else f"{v:7.3f}" for v in q))
    print("\nTous les joints : nombre à moins de 2 % de Tschopp / nombre calculable")
    for b in BANDES:
        v = np.array(stats[b], float)
        v = v[np.isfinite(v)]
        print(f"  bande ±{b:4.0f} Å : {np.sum(np.abs(v - 1) <= 0.02):3d} / {len(v):3d}   médiane {np.median(v):.4f}")


if __name__ == "__main__":
    main()
