"""
Révision article 1 -- Méthodes simples avec un RÉGLAGE UNIQUE, comme le réseau.

Une mesure réelle ne dit pas son niveau ni son type de bruit : une méthode utilisable doit garder un seul jeu de
paramètres. Le réseau n'a qu'un réglage. Ici, B1 et B2 reçoivent aussi un seul jeu de paramètres, choisi sur les
15 gabarits en MÉLANGEANT les conditions vues par le réseau à l'entraînement (aucun bruit ; blanc et corrélé à 10,
20, 30, 50 % ; PAS les rayures). On l'applique ensuite tel quel à toutes les conditions du test (rayures comprises).

Trois réglages des méthodes simples sont comparés au réseau :
  unique  : un seul jeu de paramètres pour tout (comparaison équitable) ;
  propre  : réglé sans bruit seulement (ce qu'on ferait en calibrant sur une carte propre) ;
  oracle  : un jeu par type et niveau de bruit (reglage_methodes_simples/comparaison.csv ; irréaliste, le plus
            favorable aux méthodes simples).
Famille et b : réseau contre B1 (réglage unique) + intégrale.

Sorties : revision_article1/reglage_unique/ (parametres.csv, comparaison.csv)
Usage (depuis revision_article1/) : python3 -u reglage_unique.py [--eval evaluation/complet]
"""
import argparse
import csv
import itertools
import json
import os
import time

import numpy as np

import evaluation as ev
import jeu_entrainement as je
import reglage_methodes_simples as rm

OUT = os.path.join(je.REV, "reglage_unique")
TRAIN_CONDS = [("aucun", 0.0)] + [(k, lv) for k in ("blanc", "correle") for lv in (0.1, 0.2, 0.3, 0.5)]
TEST_CONDS = [("aucun", 0.0)] + [(k, lv) for k, lvs in ev.NOISES for lv in lvs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=os.path.join(ev.OUT, "complet"))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    meta = json.load(open(os.path.join(je.OUT, "meta.json")))
    scale, sign = float(meta["scale"]), float(meta["nye_sign"])
    ev.NYE_SIGN = sign
    joints = ev.load_joints()
    idx = {id(j): i for i, j in enumerate(joints)}
    tmpl = [j for j in joints if j.role == "gabarit" and j.labels]
    test = [j for j in joints if j.role == "test" and j.labels]

    def prep(j, kind, lv, seed):
        Mn = j.M / scale
        amp = float(np.percentile(np.abs(Mn[:, :, np.abs(j.y - j.y_gb) < 20]), 99.5))
        return rm.noisy(Mn, idx[id(j)], kind, lv, amp, seed)

    # ---------- réglage unique : F1 cumulé sur toutes les conditions d'entraînement ----------
    t0 = time.time()
    acc1 = {c: np.zeros(3) for c in itertools.product(*rm.GRID_B1.values())}
    acc2 = {c: np.zeros(3) for c in itertools.product(*rm.GRID_B2.values())}
    for kind, lv in TRAIN_CONDS:
        for j in tmpl:
            N = ev.norm_i3(prep(j, kind, lv, 100))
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
        print(f"  réglage : {kind} {lv:.1f} cumulé ({time.time() - t0:.0f} s)", flush=True)
    u1 = dict(zip(rm.GRID_B1, max(acc1, key=lambda c: rm.f1_of(acc1[c]))))
    u2 = dict(zip(rm.GRID_B2, max(acc2, key=lambda c: rm.f1_of(acc2[c]))))
    clean = {}
    for r in csv.DictReader(open(os.path.join(rm.OUT, "parametres.csv"))):
        if r["bruit"] == "aucun":
            clean = (dict(sigma=float(r["B1_sigma"]), rel=float(r["B1_rel"]), dmin=int(float(r["B1_dmin"]))),
                     dict(sigma=float(r["B2_sigma"]), rel=float(r["B2_rel"]), amin=int(float(r["B2_amin"]))))
    with open(os.path.join(OUT, "parametres.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["reglage", "B1_sigma", "B1_rel", "B1_dmin", "B2_sigma", "B2_rel", "B2_amin"])
        w.writerow(["unique", u1["sigma"], u1["rel"], u1["dmin"], u2["sigma"], u2["rel"], u2["amin"]])
        w.writerow(["propre", clean[0]["sigma"], clean[0]["rel"], clean[0]["dmin"], clean[1]["sigma"], clean[1]["rel"], clean[1]["amin"]])
    print(f"Réglage unique : B1 {u1} (F1 gabarits {rm.f1_of(acc1[tuple(u1.values())]):.3f}) ; "
          f"B2 {u2} (F1 gabarits {rm.f1_of(acc2[tuple(u2.values())]):.3f})")
    print(f"Réglage propre : B1 {clean[0]} ; B2 {clean[1]}", flush=True)

    # ---------- test : mêmes cartes bruitées qu'evaluation.py ----------
    rows = []
    for kind, lv in TEST_CONDS:
        for j in test:
            X = prep(j, kind, lv, ev.NOISE_SEED)
            N = ev.norm_i3(X)
            base = dict(metal=j.metal, serie=j.series, numero=j.num, role=j.role, bruit=kind, niveau=lv)
            d1u = rm.b1(rm.smooth(N, u1["sigma"]), u1["rel"], u1["dmin"])
            dets = {"B1_unique": d1u, "B2_unique": rm.b2(rm.smooth(N, u2["sigma"]), u2["rel"], u2["amin"]),
                    "B1_propre": rm.b1(rm.smooth(N, clean[0]["sigma"]), clean[0]["rel"], clean[0]["dmin"]),
                    "B2_propre": rm.b2(rm.smooth(N, clean[1]["sigma"]), clean[1]["rel"], clean[1]["amin"])}
            for name, dd in dets.items():
                rows.append(ev.row_from(ev.evaluate(j, dd, False), dict(base, methode=name)))
            rows.append(ev.row_from(ev.evaluate(j, ev.integral_b(j, X * scale, d1u, sign), True),
                                    dict(base, methode="B1+integrale_unique")))
        print(f"  test : {kind} {lv:.1f} ({time.time() - t0:.0f} s)", flush=True)
    summ = ev.summarize(rows, ["serie", "methode", "bruit", "niveau"]) + ev.summarize(rows, ["methode", "bruit", "niveau"])
    keys = []
    for s in summ:
        keys += [k for k in s if k not in keys]
    with open(os.path.join(OUT, "comparaison.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(summ)

    net, ora = {}, {}
    for r in csv.DictReader(open(os.path.join(a.eval, "resume.csv"))):
        if r["role"] == "test" and r["methode"] == "reseau":
            net[(r.get("serie", ""), r["bruit"], float(r["niveau"]))] = r
    for r in csv.DictReader(open(os.path.join(rm.OUT, "comparaison.csv"))):
        ora[(r.get("serie", ""), r["methode"], r["bruit"], float(r["niveau"]))] = r

    def g(serie, meth, kind, lv, key="f1"):
        for s in summ:
            if s.get("serie", "") == serie and s["methode"] == meth and s["bruit"] == kind and s["niveau"] == lv:
                return s[key]
        return ""

    def f(v):
        return f"{float(v):.3f}" if v not in ("", None) else "  -  "

    def best(serie, kind, lv, tag):
        v = [x for x in (g(serie, f"B1_{tag}", kind, lv), g(serie, f"B2_{tag}", kind, lv)) if x != ""]
        return max(v) if v else ""

    def best_oracle(serie, kind, lv):
        v = [float(ora[k]["f1"]) for k in ((serie, "B1_regle", kind, lv), (serie, "B2_regle", kind, lv)) if k in ora]
        return max(v) if v else ""
    for serie in ("", "stgb001", "stgb110", "stgb111"):
        print(f"\n{serie or 'TOUTES SÉRIES'} : F1 réseau | meilleure méthode simple : réglage unique / propre / oracle"
              f"   ||  famille et |Δb| : réseau / B1 unique + intégrale")
        for kind, lv in TEST_CONDS:
            n = net.get((serie, kind, lv), {})
            print(f"  {kind:8s} {lv:4.2f}   {f(n.get('f1', ''))} | {f(best(serie, kind, lv, 'unique'))} / "
                  f"{f(best(serie, kind, lv, 'propre'))} / {f(best_oracle(serie, kind, lv))}   ||  famille "
                  f"{f(n.get('famille', ''))} / {f(g(serie, 'B1+integrale_unique', kind, lv, 'famille'))}   |Δb| "
                  f"{f(n.get('erreur_b_A', ''))} / {f(g(serie, 'B1+integrale_unique', kind, lv, 'erreur_b_A'))}")
    print(f"\nRésultats dans {OUT}")


if __name__ == "__main__":
    main()
