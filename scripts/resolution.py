"""
Révision article 1 -- Scénario « mesure » : cartes de Nye à résolution dégradée, réseau contre méthodes simples réglées.

Une mesure (HR-EBSD, GPA, 4D-STEM) donne une carte plus floue et moins fine que la simulation. Pour chaque résolution
r (Å) : la carte est floutée (gaussienne de largeur à mi-hauteur r), échantillonnée tous les r Å (le bruit éventuel
est ajouté À CETTE ÉCHELLE, comme pour un détecteur), puis réinterpolée sur la grille de 0,5 Å/pixel que lit le réseau.
  r = 0,5 Å : carte d'origine ; r = 1 ; 1,5 ; 2 ; 3 Å (échelle HRTEM-GPA / 4D-STEM ; l'HR-EBSD est bien plus grossier).
Conditions : sans bruit et bruit blanc 20 %.

Méthodes simples, deux réglages :
  « unique » (comparaison principale de l'article) : le jeu de paramètres unique de reglage_unique.py, appliqué tel
      quel à toutes les résolutions, comme le réseau qui n'a qu'un réglage (méthodes B1_unique, B2_unique,
      B1+integrale_unique) ;
  « re-réglé » (informations supplémentaires seulement) : B1 et B2 RÉGLÉS pour chaque (r, bruit) sur les 15 gabarits
      (mêmes grilles que reglage_methodes_simples.py ; méthodes B1_regle, B2_regle, B1+integrale_regle).
Le réseau sans augmentation de résolution n'est PAS réentraîné (il n'a vu que des cartes à 0,5 Å, zoom 0,85-1,15).
Test : joints avec DXA. Famille et b : réseau contre B1 réglé + intégrale.

Prérequis : reglage_unique/parametres.csv (reglage_unique.py).
Sorties : revision_article1/resolution/resultats.csv ; tableau à l'écran.
Usage (depuis revision_article1/) : python3 -u resolution.py [--modeles "unet_c9_g0.pt"]
"""
import argparse
import csv
import glob
import itertools
import json
import os
import time

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

import entrainement as en
import evaluation as ev
import jeu_entrainement as je
import reglage_methodes_simples as rm

OUT = os.path.join(je.REV, "resolution")
RESOLUTIONS = (0.5, 1.0, 1.5, 2.0, 3.0)
NOISES_R = (("aucun", 0.0), ("blanc", 0.2))


def degrade(Mn, j, r, kind, lv, amp, rng):
    """Flou (FWHM = r), échantillonnage à r Å, bruit à cette échelle, réinterpolation sur la grille d'origine."""
    if r <= 0.5 + 1e-9:
        X = Mn
        if kind != "aucun":
            X = Mn + je.noise_field(rng, Mn.shape, kind, lv, amp)
        return X
    sig = r / 2.3548
    B = gaussian_filter(Mn, sigma=(0, sig / j.dx, sig / j.dy), mode=("nearest", "wrap", "nearest"))
    nxc = max(4, int(round(j.lx / r)))
    xs_c = np.arange(nxc) * j.lx / nxc                                   # grille grossière (périodique en x)
    ys_c = np.arange(j.y[0], j.y[-1] + 1e-9, r)
    ix = (xs_c - j.x[0]) / j.dx
    iy = (ys_c - j.y[0]) / j.dy
    IX, IY = np.meshgrid(ix, iy, indexing="ij")
    C = np.stack([map_coordinates(c, [IX, IY], order=1, mode="grid-wrap") for c in B])
    if kind != "aucun":
        C = C + je.noise_field(rng, C.shape, kind, lv, amp)
    # retour sur la grille fine : coordonnées fines exprimées en indices grossiers
    fx = (j.x - xs_c[0]) / (j.lx / nxc)
    fy = np.clip((j.y - ys_c[0]) / r, 0, len(ys_c) - 1)
    FX, FY = np.meshgrid(fx, fy, indexing="ij")
    return np.stack([map_coordinates(c, [FX, FY], order=1, mode="grid-wrap") for c in C]).astype(np.float32)


def unique_params():
    """Jeu de paramètres unique des méthodes simples (reglage_unique/parametres.csv, ligne « unique »)."""
    p = os.path.join(je.REV, "reglage_unique", "parametres.csv")
    if not os.path.exists(p):
        raise SystemExit(f"{p} absent : lancer d'abord reglage_unique.py")
    for r in csv.DictReader(open(p)):
        if r["reglage"] == "unique":
            return (dict(sigma=float(r["B1_sigma"]), rel=float(r["B1_rel"]), dmin=int(float(r["B1_dmin"]))),
                    dict(sigma=float(r["B2_sigma"]), rel=float(r["B2_rel"]), amin=int(float(r["B2_amin"]))))
    raise SystemExit(f"pas de ligne « unique » dans {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeles", default="unet_c9_g*.pt")
    ap.add_argument("--sortie", default=OUT)
    a = ap.parse_args()
    out = a.sortie
    os.makedirs(out, exist_ok=True)
    meta = json.load(open(os.path.join(je.OUT, "meta.json")))
    scale, sign = float(meta["scale"]), float(meta["nye_sign"])
    ev.NYE_SIGN = sign
    paths = sorted(p for p in glob.glob(os.path.join(en.OUT, a.modeles)) if "_essai" not in p)
    if not paths:
        raise SystemExit(f"aucun modèle {a.modeles} dans {en.OUT}")
    print(f"Ensemble de {len(paths)} modèle(s) :")
    net = ev.Ensemble(paths)
    joints = ev.load_joints()
    idx = {id(j): i for i, j in enumerate(joints)}
    tmpl = [j for j in joints if j.role == "gabarit" and j.labels]
    test = [j for j in joints if j.role == "test" and j.labels]
    print(f"{len(tmpl)} gabarits pour régler les méthodes simples, {len(test)} joints de test avec DXA", flush=True)
    u1, u2 = unique_params()
    print(f"Réglage unique (appliqué à toutes les résolutions) : B1 {u1}  B2 {u2}", flush=True)

    def prep(j, r, kind, lv, seed):
        Mn = j.M / scale
        amp = float(np.percentile(np.abs(Mn[:, :, np.abs(j.y - j.y_gb) < 20]), 99.5))
        rng = np.random.default_rng([seed, idx[id(j)], int(round(r * 10)), int(round(lv * 100))])
        return degrade(Mn, j, r, kind, lv, amp, rng)

    rows, t0 = [], time.time()
    for r in RESOLUTIONS:
        for kind, lv in NOISES_R:
            maps = [(j, prep(j, r, kind, lv, s)) for j in tmpl for s in ((100, 101) if kind != "aucun" else (100,))]
            acc1 = {c: np.zeros(3) for c in itertools.product(*rm.GRID_B1.values())}
            acc2 = {c: np.zeros(3) for c in itertools.product(*rm.GRID_B2.values())}
            for j, X in maps:
                N = ev.norm_i3(X)
                for s in set(rm.GRID_B1["sigma"]) | set(rm.GRID_B2["sigma"]):
                    S = rm.smooth(N, s)
                    if s in rm.GRID_B1["sigma"]:
                        for rel, dmin in itertools.product(rm.GRID_B1["rel"], rm.GRID_B1["dmin"]):
                            q = ev.evaluate(j, rm.b1(S, rel, dmin), False)
                            acc1[(s, rel, dmin)] += (q["tp"], q["fp"], q["fn"])
                    if s in rm.GRID_B2["sigma"]:
                        for rel, amin in itertools.product(rm.GRID_B2["rel"], rm.GRID_B2["amin"]):
                            q = ev.evaluate(j, rm.b2(S, rel, amin), False)
                            acc2[(s, rel, amin)] += (q["tp"], q["fp"], q["fn"])
            p1 = dict(zip(rm.GRID_B1, max(acc1, key=lambda c: rm.f1_of(acc1[c]))))
            p2 = dict(zip(rm.GRID_B2, max(acc2, key=lambda c: rm.f1_of(acc2[c]))))
            for j in test:
                X = prep(j, r, kind, lv, 0)
                H, Bm = net(X)
                dn = en.decode(H, Bm)
                N = ev.norm_i3(X)
                d1 = rm.b1(rm.smooth(N, p1["sigma"]), p1["rel"], p1["dmin"])
                d2 = rm.b2(rm.smooth(N, p2["sigma"]), p2["rel"], p2["amin"])
                d1u = rm.b1(rm.smooth(N, u1["sigma"]), u1["rel"], u1["dmin"])
                d2u = rm.b2(rm.smooth(N, u2["sigma"]), u2["rel"], u2["amin"])
                base = dict(metal=j.metal, serie=j.series, numero=j.num, role=j.role, resolution=r, bruit=kind, niveau=lv)
                rows.append(ev.row_from(ev.evaluate(j, dn, True), dict(base, methode="reseau")))
                rows.append(ev.row_from(ev.evaluate(j, d1, False), dict(base, methode="B1_regle")))
                rows.append(ev.row_from(ev.evaluate(j, d2, False), dict(base, methode="B2_regle")))
                rows.append(ev.row_from(ev.evaluate(j, ev.integral_b(j, X * scale, d1, sign), True),
                                        dict(base, methode="B1+integrale_regle")))
                rows.append(ev.row_from(ev.evaluate(j, d1u, False), dict(base, methode="B1_unique")))
                rows.append(ev.row_from(ev.evaluate(j, d2u, False), dict(base, methode="B2_unique")))
                rows.append(ev.row_from(ev.evaluate(j, ev.integral_b(j, X * scale, d1u, sign), True),
                                        dict(base, methode="B1+integrale_unique")))
            print(f"  r = {r:3.1f} Å, {kind:6s} {lv:.1f} : B1 {p1}  B2 {p2}  ({time.time() - t0:.0f} s)", flush=True)

    summ = ev.summarize(rows, ["serie", "methode", "resolution", "bruit", "niveau"]) + \
        ev.summarize(rows, ["methode", "resolution", "bruit", "niveau"])
    keys = []
    for s in summ:
        keys += [k for k in s if k not in keys]
    with open(os.path.join(out, "resultats.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(summ)

    def g(serie, meth, r, kind, key):
        for s in summ:
            if s.get("serie", "") == serie and s["methode"] == meth and s["resolution"] == r and s["bruit"] == kind:
                return s[key]
        return ""

    def f(v):
        return f"{float(v):.3f}" if v not in ("", None) else "  -  "
    for serie in ("", "stgb001", "stgb110", "stgb111"):
        print(f"\n{serie or 'TOUTES SÉRIES'} : F1 réseau / B1 unique / B2 unique (re-réglés : B1 / B2)   |   "
              f"famille et |Δb| (Å) : réseau / B1 unique + intégrale")
        for r in RESOLUTIONS:
            for kind, lv in NOISES_R:
                print(f"  r={r:3.1f} Å {kind:6s}  F1 {f(g(serie, 'reseau', r, kind, 'f1'))} / {f(g(serie, 'B1_unique', r, kind, 'f1'))} / "
                      f"{f(g(serie, 'B2_unique', r, kind, 'f1'))} ({f(g(serie, 'B1_regle', r, kind, 'f1'))} / "
                      f"{f(g(serie, 'B2_regle', r, kind, 'f1'))})   |   famille {f(g(serie, 'reseau', r, kind, 'famille'))} / "
                      f"{f(g(serie, 'B1+integrale_unique', r, kind, 'famille'))}   |Δb| {f(g(serie, 'reseau', r, kind, 'erreur_b_A'))} / "
                      f"{f(g(serie, 'B1+integrale_unique', r, kind, 'erreur_b_A'))}")
    print(f"\nRésultats dans {out}")


if __name__ == "__main__":
    main()
