"""
Révision article 1 -- Inventaire DXA v2 : étiquettes de référence (une par dislocation) pour toute
la base de Tschopp. Remplace inventaire_dxa_tschopp.py pour la construction du jeu de données
et l'évaluation.

Différences avec la v1 :
1. Positions ABSOLUES (repère de la boîte), et position du joint lue dans nye_tschopp/<joint>.npz :
   DXA et cartes de Nye partagent exactement le même repère (plus de décalage de ~2,5 Å).
2. Une étiquette par dislocation : les segments DXA à moins de R_MERGE Å sont regroupés, et leur
   vecteur de Burgers est le FLUX à travers un plan perpendiculaire à l'axe de flexion
   (somme des b, chacun pondéré par la part de l'épaisseur selon z qu'il traverse, orienté +z).
   Une ligne découpée en fragments, ou étroitement dissociée (deux Shockley), redonne son b total ;
   un ruban large (Shockley + Hirth à ~10 Å) reste deux étiquettes.
3. Famille lue sur la norme du vecteur (indépendante du repère du grain) :
   stair-rod 0,236 a ; Hirth 0,333 a ; Shockley 0,408 a ; Frank 0,577 a ; parfaite 0,707 a ; a<100> 1,0 a.
4. Réplication selon x des boîtes courtes (les deux joints en échec dans la v1).
5. Contrôles : poids selon z de chaque étiquette (>= 1 pour une ligne complète) et contenu de Burgers
   total du joint comparé à Frank.

Rôles (décision du 11/12/2026) : « gabarit » = joints sources du nouveau CNN, exclus du test ;
« nye_invalide » = carte de Nye hors contrôle de Frank ; « test » = le reste.

Lecture seule dans GB_data/ et nye_tschopp/. Sorties dans revision_article1/inventaire_dxa_v2/ :
    etiquettes.csv   une ligne par dislocation : position absolue et relative au joint, b (boîte),
                     norme, famille, nombre de segments, poids selon z, fiabilité, rôle du joint
    joints.csv       une ligne par joint : nombre d'étiquettes par famille, contenu total vs Frank
"""

import os
import re
import csv
import glob
import warnings
from math import ceil

import numpy as np
from scipy.sparse.csgraph import connected_components

warnings.filterwarnings("ignore", message=".*OVITO.*PyPI")

# ============================================================
# Chemins et paramètres
# ============================================================
BASE = "/home/woguem/Projet_Machine_Learning_Julien"
GB_DATA = os.path.join(BASE, "GB_data")                            # lecture seule
NYE = os.path.join(BASE, "revision_article1", "nye_tschopp")       # lecture seule
OUT = os.path.join(BASE, "revision_article1", "inventaire_dxa_v2")

METALS = {"Cu": 3.615, "Al": 4.05}
SERIES = ["stgb001", "stgb110", "stgb111"]
MIN_LZ = 15.0           # Å : épaisseur minimale selon z (réplication)
MIN_LX = 12.0           # Å : longueur minimale selon x (réplication)
BAND_A = 25.0           # Å : demi-largeur de la bande autour du joint
R_MERGE = 2.5           # Å : segments plus proches = une seule dislocation
EDGE_EXCLUDE = 40.0     # Å : bords en y ignorés (repérage du joint si la carte de Nye manque)
FAMILY_TOL = 0.05       # tolérance sur |b|/a pour reconnaître une famille (ligne simple)
FAMILY_TOL_HET = 0.012  # tolérance serrée quand l'objet réunit des segments de b non parallèles
FAMILY_TOL_MIX = 0.025  # segments de familles différentes (réaction, ex. stair-rod + Shockley -> Frank)
PARALLEL_COS = 0.98     # deux segments sont « parallèles » si |cos(b_i, b_j)| > 0,98
Z_WEIGHT_MIN = 0.9      # une dislocation doit traverser toute l'épaisseur (somme des poids >= 0,9 ;
                        # elle dépasse 1 quand une partie est dissociée en segments parallèles)
FRANK_OK = (0.95, 1.05)

FAMILIES = [("stair-rod 1/6<110>", 0.2357), ("Hirth 1/3<100>", 0.3333), ("Shockley 1/6<112>", 0.4082),
            ("Frank 1/3<111>", 0.5774), ("parfaite 1/2<110>", 0.7071), ("a<100>", 1.0)]

TEMPLATES = {(m, s, n) for m in ("Cu", "Al")
             for s, n in (("stgb001", 1), ("stgb001", 29), ("stgb110", 1), ("stgb110", 22), ("stgb110", 23),
                          ("stgb110", 32), ("stgb111", 1))} | {("Cu", "stgb110", 11)}
# v2 des gabarits : + [110] #22 (Cu, Al ; zigzag vicinal de Sigma3) et Cu [110] #11 (rubans de Shockley).
# Al [110] #11 n'a aucune ligne DXA : pas retenu.


PAIR_SHOCKLEY = ("paire Shockley 1/3<110>", 0.4714)   # a/6[21-1] + a/6[-21-1] : paire de partielles à ~2 Å


def family(norm_over_a, tol=FAMILY_TOL):
    best = min(FAMILIES, key=lambda f: abs(f[1] - norm_over_a))
    return best[0] if abs(best[1] - norm_over_a) <= tol else None


def label_family(m, alat):
    """Famille d'un objet fusionné.
    Segments parallèles : famille lue sur |b| (tolérance large).
    Segments non parallèles (cœur dissocié, paire de partielles) : famille de la somme seulement si elle
    correspond à une famille avec une tolérance serrée ; sinon « paire <famille des constituants> »."""
    nb = float(np.linalg.norm(m["B"])) / alat
    if not m["heterogene"]:
        f = family(nb)
        if f is None and abs(nb - PAIR_SHOCKLEY[1]) <= FAMILY_TOL / 2:
            return PAIR_SHOCKLEY[0]          # paire de Shockley que DXA n'a pas séparée (une seule ligne)
        return f or "autre"
    f = family(nb, FAMILY_TOL_HET)
    if f is not None:
        return f
    cons = {family(float(np.linalg.norm(b)) / alat) for b in m["b_list"]}
    if None in cons:
        return "autre"
    if len(cons) == 1:                      # deux partielles de la même famille : une paire
        name = cons.pop()
        return PAIR_SHOCKLEY[0] if name.startswith("Shockley") else "paire " + name
    # familles différentes (ex. stair-rod + Shockley -> Frank) : produit de réaction, lu sur le b net
    return family(nb, FAMILY_TOL_MIX) or "autre"


def read_info(path):
    out = {}
    if os.path.exists(path):
        with open(path, errors="ignore") as f:
            for line in f:
                tok = line.split()
                if len(tok) >= 4 and re.fullmatch(r"\d+", tok[0]):
                    try:
                        out[int(tok[0])] = float(tok[1])
                    except ValueError:
                        pass
    return out


def read_frank_control():
    out = {}
    path = os.path.join(NYE, "controle.csv")
    if os.path.exists(path):
        with open(path) as f:
            for r in csv.DictReader(f):
                if r.get("rapport"):
                    out[(r["metal"], r["serie"], int(r["numero"]))] = float(r["rapport"])
    return out


# ============================================================
# DXA
# ============================================================
def run_dxa(path):
    """Segments DXA : milieu (x, y), b spatial orienté selon +z, poids selon z ; et géométrie de la boîte."""
    from ovito.io import import_file
    from ovito.modifiers import DislocationAnalysisModifier, ReplicateModifier

    pipe = import_file(path)
    cell = pipe.source.data.cell
    lx0 = float(np.linalg.norm(cell[:, 0]))
    lz0 = float(np.linalg.norm(cell[:, 2]))
    nx, nz = max(1, ceil(MIN_LX / lx0)), max(1, ceil(MIN_LZ / lz0))

    def set_pbc(frame, data):
        data.cell_.pbc = (True, False, True)

    pipe.modifiers.append(set_pbc)
    if nx > 1 or nz > 1:
        pipe.modifiers.append(ReplicateModifier(num_x=nx, num_y=1, num_z=nz))
    mod = DislocationAnalysisModifier()
    mod.input_crystal_structure = DislocationAnalysisModifier.Lattice.FCC
    pipe.modifiers.append(mod)
    data = pipe.compute()
    origin = np.asarray(data.cell[:, 3])
    lz = nz * lz0

    net = data.dislocations
    lines = getattr(net, "lines", None)
    if lines is None:
        lines = net.segments
    segs = []
    for ln in lines:
        pts = np.asarray(ln.points)
        if len(pts) < 2:
            continue
        dz = pts[-1, 2] - pts[0, 2]
        b = np.asarray(ln.spatial_burgers_vector, dtype=float)
        if dz < 0:
            b, dz = -b, -dz
        xr = float(pts[:, 0].mean() - origin[0])
        # Boîte répliquée nx fois selon x : chaque ligne existe en nx copies.
        # On ne garde que la copie de la cellule d'origine (indice 0), sinon le flux est multiplié par nx.
        if nx > 1 and int(np.floor(xr / lx0)) % nx != 0:
            continue
        segs.append(dict(x=float(xr % lx0), y=float(pts[:, 1].mean()),
                         b=b, w=float(dz / lz), true=np.asarray(ln.true_burgers_vector, dtype=float)))
    pos = np.asarray(data.particles.positions)
    st = np.asarray(data.particles["Structure Type"])
    return segs, lx0, pos, st


def boundary_y(tag, pos, st):
    f = os.path.join(NYE, f"{tag}.npz")
    if os.path.exists(f):
        return float(np.load(f)["y_gb"]), "nye"
    y = pos[:, 1]
    lo, hi = y.min() + EDGE_EXCLUDE, y.max() - EDGE_EXCLUDE
    sel = (st != 1) & (y > lo) & (y < hi)
    hist, edges = np.histogram(y[sel], bins=max(10, int((hi - lo) / 2)))
    k = int(np.argmax(hist))
    return float(0.5 * (edges[k] + edges[k + 1])), "dxa"


def merge(segs, lx):
    """Regroupe les segments proches ; b = flux à travers un plan perpendiculaire à z."""
    if not segs:
        return []
    P = np.array([[s["x"], s["y"]] for s in segs])
    dxm = P[:, None, 0] - P[None, :, 0]
    dxm = (dxm + lx / 2) % lx - lx / 2
    D = np.hypot(dxm, P[:, None, 1] - P[None, :, 1])
    _, lab = connected_components(D < R_MERGE, directed=False)
    out = []
    for g in range(lab.max() + 1):
        idx = np.nonzero(lab == g)[0]
        w = np.array([segs[i]["w"] for i in idx])
        B = sum(segs[i]["b"] * segs[i]["w"] for i in idx)
        wt = w / w.sum() if w.sum() > 0 else np.full(len(idx), 1 / len(idx))
        ang = 2 * np.pi * P[idx, 0] / lx
        x = ((np.angle((wt * np.exp(1j * ang)).sum()) % (2 * np.pi)) * lx / (2 * np.pi)) % lx
        y = float((wt * P[idx, 1]).sum())
        bl = [segs[i]["b"] for i in idx]
        het = False
        for i in range(len(bl)):
            for j in range(i + 1, len(bl)):
                c = abs(np.dot(bl[i], bl[j])) / (np.linalg.norm(bl[i]) * np.linalg.norm(bl[j]) + 1e-12)
                het |= c < PARALLEL_COS
        out.append(dict(x=float(x), y=y, B=B, w=float(w.sum()), n=len(idx), heterogene=bool(het), b_list=bl))
    return out


# ============================================================
# Main
# ============================================================
def main():
    os.makedirs(OUT, exist_ok=True)
    frank = read_frank_control()
    labels, joints = [], []
    for metal, alat in METALS.items():
        d = os.path.join(GB_DATA, f"lammps15May2015_{metal}", f"lammps15May2015_{metal}")
        for series in SERIES:
            angles = read_info(os.path.join(d, f"info.{series}.txt"))
            files = sorted(glob.glob(os.path.join(d, f"lammps15May15.{metal}.{series}_*.dat")),
                           key=lambda p: int(re.search(r"_(\d+)\.dat$", p).group(1)))
            for path in files:
                n = int(re.search(r"_(\d+)\.dat$", path).group(1))
                tag = f"{metal}_{series}_{n}"
                ratio = frank.get((metal, series, n), np.nan)
                role = ("gabarit" if (metal, series, n) in TEMPLATES
                        else "test" if FRANK_OK[0] <= ratio <= FRANK_OK[1] else "nye_invalide")
                try:
                    segs, lx, pos, st = run_dxa(path)
                    y_gb, src = boundary_y(tag, pos, st)
                    segs = [s for s in segs if abs(s["y"] - y_gb) < BAND_A]
                    merged = merge(segs, lx)
                    fams = {}
                    for k, m in enumerate(merged):
                        nb = float(np.linalg.norm(m["B"])) / alat
                        fam = label_family(m, alat)
                        ok = fam != "autre" and m["w"] >= Z_WEIGHT_MIN
                        fams[fam] = fams.get(fam, 0) + 1
                        labels.append(dict(metal=metal, serie=series, numero=n, angle=angles.get(n, ""), role=role,
                                           etiquette=k, x_A=round(m["x"], 3), y_A=round(m["y"], 3),
                                           y_rel_joint_A=round(m["y"] - y_gb, 3),
                                           bx_A=round(float(m["B"][0]), 4), by_A=round(float(m["B"][1]), 4),
                                           bz_A=round(float(m["B"][2]), 4), norme_b_sur_a=round(nb, 4),
                                           famille=fam, n_segments=m["n"], poids_z=round(m["w"], 3),
                                           heterogene=m["heterogene"], fiable=ok))
                    Btot = sum((m["B"] for m in merged), np.zeros(3))
                    joints.append(dict(metal=metal, serie=series, numero=n, angle=angles.get(n, ""), role=role,
                                       longueur_x_A=round(lx, 3), y_joint_A=round(y_gb, 3), source_y_joint=src,
                                       n_segments=len(segs), n_etiquettes=len(merged),
                                       n_fiables=sum(1 for l in labels[len(labels) - len(merged):] if l["fiable"]),
                                       familles="; ".join(f"{k}:{v}" for k, v in sorted(fams.items())),
                                       burgers_total_par_longueur=round(float(np.linalg.norm(Btot)) / lx, 5)))
                    print(f"[OK] {tag:18s} {role:12s} segments={len(segs):3d} -> étiquettes={len(merged):3d} "
                          f"{dict(sorted(fams.items()))}", flush=True)
                except Exception as e:
                    print(f"[ÉCHEC] {tag}: {type(e).__name__}: {e}", flush=True)
                    joints.append(dict(metal=metal, serie=series, numero=n, angle=angles.get(n, ""), role=role,
                                       erreur=str(e)))

    def write(p, rows):
        fields = []
        for r in rows:
            fields += [k for k in r if k not in fields]
        with open(p, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
    write(os.path.join(OUT, "etiquettes.csv"), labels)
    write(os.path.join(OUT, "joints.csv"), joints)

    print("\nÉtiquettes fiables par rôle et par famille :")
    for role in ("gabarit", "test", "nye_invalide"):
        c = {}
        for l in labels:
            if l["role"] == role and l["fiable"]:
                c[l["famille"]] = c.get(l["famille"], 0) + 1
        print(f"  {role:12s} {sum(c.values()):4d}  {dict(sorted(c.items()))}")
    n_bad = sum(1 for l in labels if not l["fiable"])
    print(f"  non fiables (famille 'autre' ou poids selon z < 0,9) : {n_bad}")
    print(f"\nRésultats dans {OUT}")


if __name__ == "__main__":
    main()
