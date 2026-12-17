"""
Révision article 1 -- Énergie par atome (EAM) de tous les joints de la base de Tschopp, sans minimisation.

Les structures de Tschopp sont déjà relaxées : on ÉVALUE seulement l'énergie de chaque atome avec le potentiel
utilisé par Tschopp (fichiers .eam.alloy fournis dans GB_data/) :
    rho_i = somme_j rho(r_ij)        E_i = F(rho_i) + 1/2 somme_j phi(r_ij)
Excès par rapport au cristal : dE_i = E_i - E_cristal (E_cristal = médiane des atomes loin du joint et des surfaces).

Contrôle : énergie du joint gamma = somme dE_i / (lx lz) (atomes à moins de BAND du joint), en mJ/m², comparée aux
valeurs de Tschopp (info.stgb*.txt ; la colonne est reconnue automatiquement).

Sorties dans revision_article1/energie_atomes/ :
  <métal>_<série>_<n>.npz   positions, dE par atome, carte dE projetée sur la grille de la carte de Nye (eV/Å^3,
                             moyenne selon z), profil le long du joint ; y_gb, lx, lz, gamma
  energies_joints.csv       gamma calculé, valeur de Tschopp, rapport, E_cristal
Usage (depuis revision_article1/) : python3 -u energie_atomes.py
"""
import csv
import glob
import os
import re
import sys
import time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

BASE = os.environ.get("REV1_BASE", "/home/woguem/Projet_Machine_Learning_Julien")
GB_DATA = os.path.join(BASE, "GB_data")                       # lecture seule
NYE = os.path.join(BASE, "revision_article1", "nye_tschopp")
OUT = os.path.join(BASE, "revision_article1", "energie_atomes")
METALS = {"Cu": ("Cu_mishin1.eam.alloy", 3.615), "Al": ("Al99.eam.alloy", 4.05)}
SERIES = ["stgb001", "stgb110", "stgb111"]
BAND = 20.0                 # Å : demi-largeur de la région du joint pour gamma
EV_A2_TO_MJ_M2 = 16021.766  # 1 eV/Å² en mJ/m²


# ============================================================
# Potentiel EAM (format setfl / eam.alloy)
# ============================================================
class EAM:
    def __init__(self, path, element):
        with open(path) as fh:
            lines = fh.read().splitlines()
        head = lines[3].split()
        names = head[1:1 + int(head[0])]
        nrho, drho, nr, dr, self.rc = lines[4].split()[:5]
        nrho, nr, drho, dr, self.rc = int(nrho), int(nr), float(drho), float(dr), float(self.rc)
        tok = " ".join(lines[5:]).split()
        p = 0
        F, RHO = {}, {}
        for name in names:
            p += 4                                           # Z, masse, a, réseau
            F[name] = np.array(tok[p:p + nrho], float); p += nrho
            RHO[name] = np.array(tok[p:p + nr], float); p += nr
        RPHI = {}
        for i, a in enumerate(names):
            for b in names[:i + 1]:
                RPHI[(a, b)] = np.array(tok[p:p + nr], float); p += nr
        if element not in names:
            raise ValueError(f"{element} absent de {path} ({names})")
        rg = np.arange(nr) * dr
        self.F = CubicSpline(np.arange(nrho) * drho, F[element])
        self.rho = CubicSpline(rg, RHO[element])
        self.rphi = CubicSpline(rg, RPHI[(element, element)])

    def energies(self, pos, box, periodic=(True, False, True)):
        """Énergie de chaque atome (eV). box = longueurs (lx, ly, lz).
        Les directions périodiques plus courtes que 2 rc + 1 Å sont répliquées : sinon la recherche de voisins
        ne garde qu'une image de chaque voisin et l'énergie est fausse."""
        n0 = len(pos)
        L = np.array(box, float)
        P = pos.copy()
        for k in range(3):
            if periodic[k] and L[k] < 2 * self.rc + 1.0:
                m = int(np.ceil((2 * self.rc + 1.0) / L[k]))
                shift = np.zeros(3)
                reps = []
                for i in range(m):
                    shift[k] = i * L[k]
                    reps.append(P + shift)
                P = np.vstack(reps)
                L[k] *= m
        size = L.copy()
        for k in range(3):
            if periodic[k]:
                P[:, k] = np.mod(P[:, k], L[k])
            else:                                            # direction non périodique : boîte « infinie »
                P[:, k] -= P[:, k].min()
                size[k] = P[:, k].max() + 3 * self.rc + 1.0
        tree = cKDTree(P, boxsize=size)
        pairs = tree.query_pairs(self.rc, output_type="ndarray")
        d = P[pairs[:, 1]] - P[pairs[:, 0]]
        for k in range(3):
            if periodic[k]:
                d[:, k] -= L[k] * np.round(d[:, k] / L[k])
        r = np.linalg.norm(d, axis=1)
        keep = r < self.rc
        pairs, r = pairs[keep], r[keep]
        rho_r = self.rho(r)
        phi_r = self.rphi(r) / r
        n = len(P)
        rho = np.bincount(pairs[:, 0], rho_r, n) + np.bincount(pairs[:, 1], rho_r, n)
        pair = np.bincount(pairs[:, 0], phi_r, n) + np.bincount(pairs[:, 1], phi_r, n)
        return (self.F(rho) + 0.5 * pair)[:n0]


# ============================================================
# Lecture des fichiers de Tschopp
# ============================================================
def read_data(path):
    """Fichier de données LAMMPS (style atomic) : positions et boîte."""
    lo, hi, pos = {}, {}, []
    with open(path) as fh:
        lines = fh.read().splitlines()
    for ln in lines[:40]:
        t = ln.split()
        for ax in "xyz":
            if len(t) >= 4 and t[2] == f"{ax}lo" and t[3] == f"{ax}hi":
                lo[ax], hi[ax] = float(t[0]), float(t[1])
    k = next(i for i, ln in enumerate(lines) if ln.strip().startswith("Atoms"))
    for ln in lines[k + 1:]:
        t = ln.split()
        if not t:
            if pos:
                break
            continue
        if not re.fullmatch(r"\d+", t[0]):
            break
        pos.append([float(t[2]), float(t[3]), float(t[4])])
    pos = np.array(pos)
    box = np.array([hi[a] - lo[a] for a in "xyz"])
    return pos, box, np.array([lo[a] for a in "xyz"])


def read_info_rows(path):
    """{numéro: [nombres de la ligne]} de info.stgb*.txt."""
    out = {}
    if os.path.exists(path):
        with open(path, errors="ignore") as fh:
            for ln in fh:
                t = ln.split()
                if len(t) >= 3 and re.fullmatch(r"\d+", t[0]):
                    vals = []
                    for x in t[1:]:
                        try:
                            vals.append(float(x))
                        except ValueError:
                            vals.append(np.nan)
                    out[int(t[0])] = vals
    return out


# ============================================================
# Main
# ============================================================
def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for metal, (pot, alat) in METALS.items():
        d = os.path.join(GB_DATA, f"lammps15May2015_{metal}", f"lammps15May2015_{metal}")
        eam = EAM(os.path.join(d, pot), metal)
        print(f"{metal} : potentiel {pot}, rayon de coupure {eam.rc:.3f} Å", flush=True)
        for series in SERIES:
            info = read_info_rows(os.path.join(d, f"info.{series}.txt"))
            files = sorted(glob.glob(os.path.join(d, f"lammps15May15.{metal}.{series}_*.dat")),
                           key=lambda p: int(re.search(r"_(\d+)\.dat$", p).group(1)))
            for path in files:
                n = int(re.search(r"_(\d+)\.dat$", path).group(1))
                tag = f"{metal}_{series}_{n}"
                t0 = time.time()
                pos, box, lo = read_data(path)
                E = eam.energies(pos, box)
                nz = os.path.join(NYE, f"{tag}.npz")
                if os.path.exists(nz):
                    z = np.load(nz)
                    y_gb, gx, gy = float(z["y_gb"]), np.asarray(z["x"]), np.asarray(z["y"])
                else:
                    z, y_gb = None, None
                y = pos[:, 1]
                surf = np.minimum(y - y.min(), y.max() - y)          # distance aux surfaces libres
                bulk = surf > 3 * eam.rc
                if y_gb is None:                                     # joint = maximum d'énergie loin des surfaces
                    h, e = np.histogram(y[bulk], bins=200, weights=E[bulk] - np.median(E[bulk]))
                    y_gb = float(0.5 * (e[np.argmax(h)] + e[np.argmax(h) + 1]))
                far = bulk & (np.abs(y - y_gb) > BAND + 5)
                e_cr = float(np.median(E[far]))
                dE = E - e_cr
                reg = (np.abs(y - y_gb) < BAND) & bulk
                gamma = float(dE[reg].sum() / (box[0] * box[2]) * EV_A2_TO_MJ_M2)
                rec = dict(metal=metal, serie=series, numero=n, angle=(info.get(n) or [np.nan])[0],
                           gamma_calcule=round(gamma, 2), E_cristal_eV=round(e_cr, 5), n_atomes=len(pos),
                           info_tschopp=" ".join(f"{v:g}" for v in info.get(n, [])))
                rows.append(rec)
                # carte dE sur la grille de la carte de Nye (si elle existe) : densité moyenne selon z
                save = dict(pos=pos.astype(np.float32), dE=dE.astype(np.float32), y_gb=y_gb, lx=box[0], lz=box[2],
                            lo=lo, gamma=gamma, E_cristal=e_cr)
                if z is not None:
                    dx, dy = float(z["lx"]) / len(gx), float(gy[1] - gy[0])
                    ix = np.floor(np.mod(pos[:, 0], float(z["lx"])) / dx).astype(int) % len(gx)
                    iy = np.floor((pos[:, 1] - gy[0]) / dy + 0.5).astype(int)
                    ok = (iy >= 0) & (iy < len(gy))
                    Mp = np.zeros((len(gx), len(gy)))
                    np.add.at(Mp, (ix[ok], iy[ok]), dE[ok])
                    lzz = float(z["lz"]) if "lz" in z else box[2]
                    save.update(carte=(Mp / (dx * dy * lzz)).astype(np.float32), x=gx, y=gy,
                                profil=(Mp[:, np.abs(gy - y_gb) < 6].sum(axis=1) / (dx * lzz)).astype(np.float32))
                np.savez_compressed(os.path.join(OUT, f"{tag}.npz"), **save)
                print(f"[OK] {tag:18s} atomes={len(pos):6d} E_cristal={e_cr:.4f} eV  gamma={gamma:8.1f} mJ/m²  "
                      f"| Tschopp : {rec['info_tschopp']}  ({time.time() - t0:.1f} s)", flush=True)

    # info.stgb*.txt (identique pour Cu et Al) : angle, gamma(Al), gamma(Cu), indices de Miller
    COL = {"Al": 1, "Cu": 2}
    for r in rows:
        v = r["info_tschopp"].split()
        c = COL[r["metal"]]
        t = float(v[c]) if len(v) > c else np.nan
        r["gamma_tschopp"] = t
        r["rapport"] = round(r["gamma_calcule"] / t, 4) if t and t > 0 else ""
    with open(os.path.join(OUT, "energies_joints.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for metal in METALS:
        q = np.array([r["rapport"] for r in rows if r["rapport"] != "" and r["metal"] == metal], float)
        ec = np.array([r["E_cristal_eV"] for r in rows if r["metal"] == metal])
        if len(q):
            print(f"\n{metal} : E_cristal médiane {np.median(ec):.4f} eV (min {ec.min():.4f}, max {ec.max():.4f}) ; "
                  f"gamma calculé / Tschopp : médiane {np.median(q):.4f}, 5-95 % {np.percentile(q, 5):.3f}-"
                  f"{np.percentile(q, 95):.3f} ({len(q)} joints)")
    print(f"Résultats dans {OUT}")


if __name__ == "__main__":
    main()
