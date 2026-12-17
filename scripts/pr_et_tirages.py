"""
Révision article 1 -- (1) courbes précision-rappel ; (2) dispersion sur 3 tirages de bruit.

(1) Sans bruit, joints de test avec DXA : on fait varier le seuil de détection
      réseau : seuil sur la probabilité (0,05 à 0,95 ; point de fonctionnement : seuil choisi sur la validation)
      B1_unique, B2_unique (article) : seuil relatif, σ et distance / aire du RÉGLAGE UNIQUE (reglage_unique/parametres.csv)
      B1_propre, B2_propre (informations supplémentaires) : idem avec σ et distance / aire réglés sur cartes propres
    -> précision et rappel cumulés, précision moyenne (AP), figure pr.png (toutes séries, [001], [110], [111]).
(2) Bruit blanc, corrélé et rayures à 20 % et 50 %, tirages 0, 1, 2 (le tirage 0 est celui d'evaluation.py) :
    réseau ; B1_unique et B2_unique (réglage unique, article) ; B1 et B2 (réglage oracle, informations
    supplémentaires) -> F1 moyen et écart-type.
Prérequis : reglage_unique/parametres.csv et reglage_methodes_simples/parametres.csv.

Sorties : revision_article1/pr_tirages/ (pr.csv, pr.png, tirages.csv)
Usage (depuis revision_article1/) : python3 -u pr_et_tirages.py [--modeles "unet_c9_g0.pt"]
      python3 -u pr_et_tirages.py --ap-graines   : AP de chaque réseau seul (graines 0, 1, 2) et de l'ensemble,
                                                   cartes propres, tous axes et [110] -> pr_tirages/ap_graines.csv
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np

import entrainement as en
import evaluation as ev
import jeu_entrainement as je
import reglage_methodes_simples as rm

OUT = os.path.join(je.REV, "pr_tirages")
THR_NET = np.round(np.concatenate([np.arange(0.05, 0.3, 0.05), np.arange(0.3, 0.96, 0.05)]), 3)
THR_REL = np.round(np.arange(0.05, 0.96, 0.05), 3)
SERIES = ("", "stgb001", "stgb110", "stgb111")
NAMES = {"": "toutes séries", "stgb001": "[001]", "stgb110": "[110]", "stgb111": "[111]"}
COND = [(k, lv) for k in ("blanc", "correle", "rayures") for lv in (0.2, 0.5)]
SEEDS = (0, 1, 2)
COLORS = {"reseau": "#257de0", "B1_unique": "#f47230", "B2_unique": "#00b894", "B1_propre": "#f4a780", "B2_propre": "#7fd8c4"}
LABELS = {"reseau": "réseau", "B1_unique": "B1 réglage unique", "B2_unique": "B2 réglage unique",
          "B1_propre": "B1 réglé sur cartes propres", "B2_propre": "B2 réglé sur cartes propres"}
M_PR = ("reseau", "B1_unique", "B2_unique", "B1_propre", "B2_propre")


def tuned_params():
    p = {}
    with open(os.path.join(rm.OUT, "parametres.csv")) as fh:
        for r in csv.DictReader(fh):
            p[(r["bruit"], float(r["niveau"]))] = (
                dict(sigma=float(r["B1_sigma"]), rel=float(r["B1_rel"]), dmin=int(float(r["B1_dmin"]))),
                dict(sigma=float(r["B2_sigma"]), rel=float(r["B2_rel"]), amin=int(float(r["B2_amin"]))))
    return p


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


def counts(j, dets, fam):
    r = ev.evaluate(j, dets, fam)
    return np.array([r["tp"], r["fp"], r["fn"]])


def ap_of(P, R):
    """Précision moyenne : aire sous la courbe précision-rappel (précision rendue décroissante, rappel croissant)."""
    o = np.argsort(R)
    R, P = np.asarray(R)[o], np.asarray(P)[o]
    P = np.maximum.accumulate(P[::-1])[::-1]
    R = np.concatenate([[0], R])
    return float(np.sum(np.diff(R) * P))


def ap_graines(paths, scale):
    """AP sur cartes propres (joints de test avec DXA) pour chaque réseau seul et pour l'ensemble."""
    joints = ev.load_joints()
    test = [j for j in joints if j.role == "test" and j.labels]
    modeles = [(os.path.basename(p), [p]) for p in paths] + [("ensemble", paths)]
    rows = []
    print("\nAP SUR CARTES PROPRES : chaque réseau seul, puis l'ensemble")
    res = {}
    for nom, pp in modeles:
        net = ev.Ensemble(pp)
        acc = {(s, t): np.zeros(3) for s in SERIES for t in THR_NET}
        for j in test:
            H, B = net(j.M / scale)
            for s in ("", j.series):
                for t in THR_NET:
                    acc[(s, t)] += counts(j, en.decode(H, B, thr=float(t)), True)
        for s in SERIES:
            PR = []
            for t in THR_NET:
                tp, fp, fn = acc[(s, t)]
                if tp + fn == 0:
                    continue
                PR.append((tp / (tp + fp) if tp + fp else 1.0, tp / (tp + fn)))
            if not PR:
                continue
            a_ = ap_of([x[0] for x in PR], [x[1] for x in PR])
            res[(nom, s)] = a_
            rows.append(dict(modele=nom, serie=s or "toutes", ap=round(a_, 4)))
            print(f"  {nom:16s} {NAMES[s]:14s} AP {a_:.3f}", flush=True)
    for s in SERIES:
        v = [res[(os.path.basename(p), s)] for p in paths if (os.path.basename(p), s) in res]
        if len(v) > 1:
            print(f"  graines seules {NAMES[s]:14s} AP {np.mean(v):.3f} ± {np.std(v, ddof=1):.3f} ; ensemble {res.get(('ensemble', s), float('nan')):.3f}")
    with open(os.path.join(OUT, "ap_graines.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeles", default="unet_c9_g*.pt")
    ap.add_argument("--ap-graines", action="store_true", help="seulement l'AP de chaque réseau seul et de l'ensemble (cartes propres)")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    meta = json.load(open(os.path.join(je.OUT, "meta.json")))
    scale = float(meta["scale"])
    paths = sorted(p for p in glob.glob(os.path.join(en.OUT, a.modeles)) if "_essai" not in p)
    if not paths:
        raise SystemExit(f"aucun modèle {a.modeles} dans {en.OUT}")
    if a.ap_graines:
        ap_graines(paths, scale)
        return
    print(f"Ensemble de {len(paths)} modèle(s) :")
    net = ev.Ensemble(paths)
    joints = ev.load_joints()
    idx = {id(j): i for i, j in enumerate(joints)}
    test = [j for j in joints if j.role == "test" and j.labels]
    params = tuned_params()
    p1, p2 = params[("aucun", 0.0)]             # réglés sur cartes propres (informations supplémentaires)
    u1, u2 = unique_params()                    # réglage unique (article)
    print(f"Réglage unique : B1 {u1}  B2 {u2} ; réglage sur cartes propres : B1 {p1}  B2 {p2}", flush=True)
    t0 = time.time()

    # ---------------- (1) précision-rappel, sans bruit ----------------
    acc = {(s, m, t): np.zeros(3) for s in SERIES for m in M_PR
           for t in (THR_NET if m == "reseau" else THR_REL)}
    for j in test:
        X = j.M / scale
        H, B = net(X)
        N = ev.norm_i3(X)
        S1, S2 = rm.smooth(N, p1["sigma"]), rm.smooth(N, p2["sigma"])
        U1, U2 = rm.smooth(N, u1["sigma"]), rm.smooth(N, u2["sigma"])
        for s in ("", j.series):
            for t in THR_NET:
                acc[(s, "reseau", t)] += counts(j, en.decode(H, B, thr=float(t)), True)
            for t in THR_REL:
                acc[(s, "B1_unique", t)] += counts(j, rm.b1(U1, float(t), u1["dmin"]), False)
                acc[(s, "B2_unique", t)] += counts(j, rm.b2(U2, float(t), u2["amin"]), False)
                acc[(s, "B1_propre", t)] += counts(j, rm.b1(S1, float(t), p1["dmin"]), False)
                acc[(s, "B2_propre", t)] += counts(j, rm.b2(S2, float(t), p2["amin"]), False)
    print(f"précision-rappel : {len(test)} joints ({time.time() - t0:.0f} s)", flush=True)
    rows, curves = [], {}
    for (s, m, t), (tp, fp, fn) in acc.items():
        P = tp / (tp + fp) if tp + fp else 1.0
        R = tp / (tp + fn) if tp + fn else 0.0
        rows.append(dict(serie=s or "toutes", methode=m, seuil=t, precision=round(P, 4), rappel=round(R, 4),
                         f1=round(2 * P * R / (P + R), 4) if P + R else 0.0))
        curves.setdefault((s, m), []).append((t, P, R))
    with open(os.path.join(OUT, "pr.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nPRÉCISION MOYENNE (AP) et meilleur F1 sur la courbe ; point de fonctionnement entre parenthèses")
    op = {"reseau": round(en.PEAK_THR, 2), "B1_unique": u1["rel"], "B2_unique": u2["rel"], "B1_propre": p1["rel"], "B2_propre": p2["rel"]}
    present = {s for s in SERIES if acc[(s, "reseau", THR_NET[0])][0] + acc[(s, "reseau", THR_NET[0])][2] > 0}
    for s in [x for x in SERIES if x in present]:
        line = []
        for m in M_PR:
            c = sorted(curves[(s, m)])
            P, R = [x[1] for x in c], [x[2] for x in c]
            f1 = [2 * p * r / (p + r) if p + r else 0 for p, r in zip(P, R)]
            fop = [f for (t, *_), f in zip(c, f1) if abs(t - op[m]) < 1e-6]
            line.append(f"{LABELS[m]} AP {ap_of(P, R):.3f}, F1 max {max(f1):.3f} ({fop[0] if fop else float('nan'):.3f})")
        print(f"  {NAMES[s]:14s} " + " | ".join(line))
    figure(curves, op, present)

    # ---------------- (2) trois tirages de bruit ----------------
    res = {}
    for kind, lv in COND:
        q1, q2 = params[(kind, lv)]
        for seed in SEEDS:
            c = {(s, m): np.zeros(3) for s in SERIES for m in ("reseau", "B1", "B2", "B1_unique", "B2_unique")}
            for j in test:
                Mn = j.M / scale
                amp = float(np.percentile(np.abs(Mn[:, :, np.abs(j.y - j.y_gb) < 20]), 99.5))
                X = rm.noisy(Mn, idx[id(j)], kind, lv, amp, seed)
                H, B = net(X)
                N = ev.norm_i3(X)
                for s in ("", j.series):
                    c[(s, "reseau")] += counts(j, en.decode(H, B), True)
                    c[(s, "B1")] += counts(j, rm.b1(rm.smooth(N, q1["sigma"]), q1["rel"], q1["dmin"]), False)
                    c[(s, "B2")] += counts(j, rm.b2(rm.smooth(N, q2["sigma"]), q2["rel"], q2["amin"]), False)
                    c[(s, "B1_unique")] += counts(j, rm.b1(rm.smooth(N, u1["sigma"]), u1["rel"], u1["dmin"]), False)
                    c[(s, "B2_unique")] += counts(j, rm.b2(rm.smooth(N, u2["sigma"]), u2["rel"], u2["amin"]), False)
            for k, v in c.items():
                res.setdefault((kind, lv) + k, []).append(rm.f1_of(v))
        print(f"  tirages {kind:8s} {lv:.1f} faits ({time.time() - t0:.0f} s)", flush=True)
    out = []
    for (kind, lv, s, m), v in res.items():
        out.append(dict(bruit=kind, niveau=lv, serie=s or "toutes", methode=m, f1_moyen=round(float(np.mean(v)), 4),
                        f1_ecart_type=round(float(np.std(v, ddof=1)), 4), tirages=" ".join(f"{x:.4f}" for x in v)))
    with open(os.path.join(OUT, "tirages.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("\nF1 SUR 3 TIRAGES DE BRUIT (moyenne ± écart-type) : réseau | B1 unique | B2 unique | B1 oracle | B2 oracle")
    for s in [x for x in SERIES if x in present]:
        print(f"  {NAMES[s]}")
        for kind, lv in COND:
            cells = []
            for m in ("reseau", "B1_unique", "B2_unique", "B1", "B2"):
                v = res[(kind, lv, s, m)]
                cells.append(f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}")
            print(f"    {kind:8s} {lv:.1f}   " + " | ".join(cells))
    print(f"\nRésultats dans {OUT}")


def figure(curves, op, present):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(15, 4.0), sharex=True, sharey=True)
    for ax, s in zip(axs, SERIES):
        if s not in present:
            ax.text(0.5, 0.5, "aucun cœur DXA", ha="center", transform=ax.transAxes, color="0.4")
            ax.set_title(NAMES[s], fontsize=11)
            continue
        for m in ("reseau", "B1_unique", "B2_unique"):
            c = sorted(curves[(s, m)], key=lambda x: x[2])
            ax.plot([x[2] for x in c], [x[1] for x in c], color=COLORS[m], lw=2, label=LABELS[m])
            pt = [x for x in c if abs(x[0] - op[m]) < 1e-6]
            if pt:
                ax.plot(pt[0][2], pt[0][1], "o", color=COLORS[m], ms=8, mec="white", mew=2)
        ax.set_title(NAMES[s], fontsize=11)
        ax.set_xlabel("rappel")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("précision")
    axs[0].legend(loc="lower left", frameon=False, fontsize=9)
    fig.suptitle("Courbes précision–rappel sur le test, sans bruit (point : seuil de fonctionnement)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pr.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
