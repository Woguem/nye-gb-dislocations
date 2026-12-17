"""
Révision article 1 -- Méthodes simples RÉGLÉES sur les mêmes gabarits que le réseau, puis comparées sur le même test.

But : une comparaison inattaquable. Pour chaque condition de bruit (aucun ; blanc, corrélé, rayures à 10, 20, 30,
50 %), on choisit les paramètres de B1 et B2 qui maximisent le F1 sur les 15 joints GABARITS (ceux qui ont servi à
entraîner le réseau), avec deux tirages de bruit indépendants de ceux du test. On les applique ensuite aux joints
de TEST avec lignes DXA, avec exactement les mêmes cartes bruitées que evaluation.py (même graine, même ordre).

Réglage « oracle » : un jeu de paramètres par type ET par niveau de bruit, y compris les rayures que le réseau n'a
jamais vues. C'est le cas le plus favorable aux méthodes simples ; le réseau, lui, garde un seul réglage partout.

  B1 (maxima locaux)     : lissage gaussien sigma, seuil relatif, distance minimale entre maxima
  B2 (zones connexes)    : lissage gaussien sigma, seuil relatif, aire minimale
  B1+intégrale           : positions de B1 réglé, b = intégrale de alpha_i3 (cellule de Voronoï), famille lue sur |b|

Sorties dans revision_article1/reglage_methodes_simples/ : parametres.csv, comparaison.csv
Usage (depuis revision_article1/) : python3 -u reglage_methodes_simples.py [--eval evaluation/complet]
"""
import argparse
import csv
import itertools
import json
import os
import time

import numpy as np
from scipy.ndimage import gaussian_filter, label as cc_label, maximum_filter

import evaluation as ev
import jeu_entrainement as je

OUT = os.path.join(je.REV, "reglage_methodes_simples")
GRID_B1 = dict(sigma=(0.5, 1.0, 1.5, 2.0, 3.0, 4.0), rel=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6), dmin=(2, 3, 4, 6))
GRID_B2 = dict(sigma=(0.0, 1.0, 2.0, 3.0, 4.0), rel=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7), amin=(1, 4, 9))
TUNE_SEEDS = (100, 101)            # tirages de bruit du réglage (le test utilise la graine 0 d'evaluation.py)
DEFAULT_B1 = dict(sigma=1.0, rel=0.3, dmin=3)
DEFAULT_B2 = dict(sigma=0.0, rel=0.5, amin=1)


def smooth(N, s):
    return gaussian_filter(N, s, mode=("wrap", "nearest")) if s > 0 else N


def b1(S, rel, dmin):
    w = 2 * dmin + 1
    pk = (S == maximum_filter(S, size=w, mode=("wrap", "nearest"))) & (S > rel * S.max())
    return [(float(i), float(k)) for i, k in zip(*np.nonzero(pk))]


def b2(S, rel, amin):
    """Zones connexes au-dessus de rel x max (recollées à travers le bord périodique en x), centroïde pondéré ;
    zones de moins de amin pixels ignorées. Vectorisé (même résultat que evaluation.baseline_b2 pour amin = 1)."""
    nx = S.shape[0]
    lab, n = cc_label(S > rel * S.max())
    if n == 0:
        return []
    parent = np.arange(n + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for k in range(S.shape[1]):
        a, b = lab[0, k], lab[-1, k]
        if a and b:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    root = np.array([find(i) for i in range(n + 1)])
    ii, kk = np.nonzero(lab)
    r = root[lab[ii, kk]]
    w = S[ii, kk]
    ang = 2 * np.pi * ii / nx
    cnt = np.bincount(r, minlength=n + 1)
    sw = np.bincount(r, w, n + 1)
    sc = np.bincount(r, w * np.cos(ang), n + 1)
    ss = np.bincount(r, w * np.sin(ang), n + 1)
    sk = np.bincount(r, w * kk, n + 1)
    out = []
    for q in np.nonzero(cnt >= max(amin, 1))[0]:
        if q == 0 or sw[q] <= 0:
            continue
        xi = (np.arctan2(ss[q], sc[q]) % (2 * np.pi)) * nx / (2 * np.pi)
        out.append((float(xi), float(sk[q] / sw[q])))
    return out


def noisy(Mn, j_index, kind, lv, amp, seed):
    if kind == "aucun":
        return Mn
    rng = np.random.default_rng([seed, j_index, [n for n, _ in ev.NOISES].index(kind), int(round(lv * 100))])
    return Mn + je.noise_field(rng, Mn.shape, kind, lv, amp)


def f1_of(counts):
    tp, fp, fn = counts
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=os.path.join(ev.OUT, "complet"), help="évaluation du réseau à comparer")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    meta = json.load(open(os.path.join(je.OUT, "meta.json")))
    scale, sign = float(meta["scale"]), float(meta["nye_sign"])
    ev.NYE_SIGN = sign
    joints = ev.load_joints()                       # même ordre qu'evaluation.py (indices de bruit identiques)
    idx = {id(j): i for i, j in enumerate(joints)}
    tmpl = [j for j in joints if j.role == "gabarit" and j.labels]
    test = [j for j in joints if j.role == "test" and j.labels]
    conds = [("aucun", 0.0)] + [(k, lv) for k, lvs in ev.NOISES for lv in lvs]
    print(f"Réglage sur {len(tmpl)} gabarits ({len(TUNE_SEEDS)} tirages de bruit), test sur {len(test)} joints avec DXA ; "
          f"{len(conds)} conditions", flush=True)

    def prep(j, kind, lv, seed):
        Mn = j.M / scale
        amp = float(np.percentile(np.abs(Mn[:, :, np.abs(j.y - j.y_gb) < 20]), 99.5))
        return noisy(Mn, idx[id(j)], kind, lv, amp, seed)

    params, rows = [], []
    t0 = time.time()
    for kind, lv in conds:
        # ---------- réglage sur les gabarits ----------
        maps = [(j, prep(j, kind, lv, s)) for j in tmpl for s in (TUNE_SEEDS if kind != "aucun" else (0,))]
        acc1 = {c: np.zeros(3) for c in itertools.product(*GRID_B1.values())}
        acc2 = {c: np.zeros(3) for c in itertools.product(*GRID_B2.values())}
        for j, X in maps:
            N = ev.norm_i3(X)
            for s in set(GRID_B1["sigma"]) | set(GRID_B2["sigma"]):
                S = smooth(N, s)
                if s in GRID_B1["sigma"]:
                    for rel, dmin in itertools.product(GRID_B1["rel"], GRID_B1["dmin"]):
                        r = ev.evaluate(j, b1(S, rel, dmin), False)
                        acc1[(s, rel, dmin)] += (r["tp"], r["fp"], r["fn"])
                if s in GRID_B2["sigma"]:
                    for rel, amin in itertools.product(GRID_B2["rel"], GRID_B2["amin"]):
                        r = ev.evaluate(j, b2(S, rel, amin), False)
                        acc2[(s, rel, amin)] += (r["tp"], r["fp"], r["fn"])
        best1 = max(acc1, key=lambda c: f1_of(acc1[c]))
        best2 = max(acc2, key=lambda c: f1_of(acc2[c]))
        p1, p2 = dict(zip(GRID_B1, best1)), dict(zip(GRID_B2, best2))
        params.append(dict(bruit=kind, niveau=lv, **{f"B1_{k}": v for k, v in p1.items()}, F1_gabarits_B1=round(f1_of(acc1[best1]), 4),
                           **{f"B2_{k}": v for k, v in p2.items()}, F1_gabarits_B2=round(f1_of(acc2[best2]), 4)))
        # ---------- test : mêmes cartes bruitées qu'evaluation.py ----------
        for j in test:
            X = prep(j, kind, lv, ev.NOISE_SEED)
            N = ev.norm_i3(X)
            base = dict(metal=j.metal, serie=j.series, numero=j.num, angle=j.angle, role=j.role, reference="dxa",
                        bruit=kind, niveau=lv)
            d1 = b1(smooth(N, p1["sigma"]), p1["rel"], p1["dmin"])
            d1d = b1(smooth(N, DEFAULT_B1["sigma"]), DEFAULT_B1["rel"], DEFAULT_B1["dmin"])
            d2 = b2(smooth(N, p2["sigma"]), p2["rel"], p2["amin"])
            d2d = b2(smooth(N, DEFAULT_B2["sigma"]), DEFAULT_B2["rel"], DEFAULT_B2["amin"])
            for name, dd, fam in (("B1_regle", d1, False), ("B1_defaut", d1d, False), ("B2_regle", d2, False),
                                  ("B2_defaut", d2d, False), ("B1+integrale_regle", ev.integral_b(j, X * scale, d1, sign), True)):
                rows.append(ev.row_from(ev.evaluate(j, dd, fam), dict(base, methode=name)))
        print(f"  {kind:8s} {lv:4.2f}  B1 réglé {p1} (F1 gabarits {f1_of(acc1[best1]):.3f})  "
              f"B2 réglé {p2} (F1 gabarits {f1_of(acc2[best2]):.3f})  ({time.time() - t0:.0f} s)", flush=True)

    with open(os.path.join(OUT, "parametres.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(params[0]))
        w.writeheader()
        w.writerows(params)
    summ = ev.summarize(rows, ["serie", "methode", "bruit", "niveau"]) + ev.summarize(rows, ["methode", "bruit", "niveau"])
    keys = []
    for s in summ:
        keys += [k for k in s if k not in keys]
    with open(os.path.join(OUT, "comparaison.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(summ)

    # Réseau : relu dans le résumé de son évaluation (mêmes joints, mêmes cartes bruitées)
    net = {}
    rp = os.path.join(a.eval, "resume.csv")
    if os.path.exists(rp):
        for r in csv.DictReader(open(rp)):
            if r["role"] == "test" and r["methode"] == "reseau":
                net[(r.get("serie", ""), r["bruit"], float(r["niveau"]))] = r

    def g(serie, meth, kind, lv, key="f1"):
        for s in summ:
            if s.get("serie", "") == serie and s["methode"] == meth and s["bruit"] == kind and s["niveau"] == lv:
                return s[key]
        return ""

    def fmt(v):
        return f"{float(v):.3f}" if v not in ("", None) else "  -  "
    print("\nF1 SUR LE TEST (joints avec DXA), toutes séries : réseau (réglage unique) contre méthodes simples")
    print(f"  {'bruit':8s} {'niv.':>4s}   {'réseau':>6s}   {'B1 déf.':>7s} {'B1 réglé':>8s}   {'B2 déf.':>7s} {'B2 réglé':>8s}")
    for kind, lv in conds:
        n = net.get(("", kind, lv), {})
        print(f"  {kind:8s} {lv:4.2f}   {fmt(n.get('f1', '')):>6s}   {fmt(g('', 'B1_defaut', kind, lv)):>7s} "
              f"{fmt(g('', 'B1_regle', kind, lv)):>8s}   {fmt(g('', 'B2_defaut', kind, lv)):>7s} {fmt(g('', 'B2_regle', kind, lv)):>8s}")
    for serie in ("stgb001", "stgb110", "stgb111"):
        print(f"\n  {serie} : F1 réseau / meilleure méthode simple réglée (B1 ou B2)  |  famille et |Δb| : réseau / B1+intégrale réglé")
        for kind, lv in conds:
            if lv not in (0.0, 0.2, 0.5):
                continue
            n = net.get((serie, kind, lv), {})
            bb = max([v for v in (g(serie, "B1_regle", kind, lv), g(serie, "B2_regle", kind, lv)) if v != ""] or [0])
            print(f"    {kind:8s} {lv:4.2f}   F1 {fmt(n.get('f1', ''))} / {fmt(bb)}   famille {fmt(n.get('famille', ''))} / "
                  f"{fmt(g(serie, 'B1+integrale_regle', kind, lv, 'famille'))}   |Δb| {fmt(n.get('erreur_b_A', ''))} / "
                  f"{fmt(g(serie, 'B1+integrale_regle', kind, lv, 'erreur_b_A'))} Å")
    print(f"\nRésultats dans {OUT}")


if __name__ == "__main__":
    main()
