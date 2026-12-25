"""
Révision article 1 -- Physique (niveau 6) : énergies de joint, Read-Shockley, énergie par dislocation prédite, Cu / Al.

Entrées : energie_atomes/energies_joints.csv (énergies recalculées = Tschopp), evaluation/complet/detections.csv
(détections du réseau sans bruit), inventaire_dxa_v2/etiquettes.csv (DXA).

(1) Read-Shockley aux faibles désorientations (par rapport à la référence cristalline la plus proche) :
      gamma = gamma0 * t * (A - ln t),  t en radians ; théorie isotrope : gamma0 = mu b / (4 pi (1 - nu))
    [001] : t = theta (b = a) pour theta <= 15° et t = 90° - theta (b = a/sqrt2) pour theta >= 75° ;
    [110] : t = theta et t = 180° - theta (b = a/sqrt2) pour t <= 15° ; [111] : t = theta (b = a/sqrt2), t <= 22°.
(2) Énergie par dislocation PRÉDITE : E_d = gamma * D, D = lx / (nombre de défauts prédits). Si les défauts du réseau
    portent l'énergie du joint, E_d / K = ln(D / b) + c, avec K = mu b^2 / (4 pi (1 - nu)) et b = |b| PRÉDIT :
    pente attendue 1 (théorie isotrope). Même calcul avec les lignes DXA pour comparaison.
(3) Cu / Al au même angle : familles prédites et familles DXA (énergie de faute d'empilement : Cu 44, Al 146 mJ/m²).

Constantes élastiques des potentiels (GPa) : Cu Mishin 2001 : C11 169,9 C12 122,6 C44 76,2 ;
Al Mishin 1999 : C11 113,8 C12 61,6 C44 31,6 ; moyennes de Voigt pour mu et nu.
Sorties : revision_article1/physique/ (read_shockley.png, energie_par_dislocation.png, tableaux .csv)
Usage (depuis revision_article1/) : python3 -u physique.py [--eval evaluation/complet]
"""
import argparse
import csv
import os

import numpy as np
from scipy.optimize import curve_fit

BASE = os.environ.get("REV1_BASE", "/home/woguem/Projet_Machine_Learning_Julien")
REV = os.path.join(BASE, "revision_article1")
OUT = os.path.join(REV, "physique")
EV_A2 = 16021.766                       # mJ/m² par eV/Å²
GPA = 0.0062415                         # eV/Å³ par GPa
ELAST = {"Cu": (169.9, 122.6, 76.2, 3.615, 44.0), "Al": (113.8, 61.6, 31.6, 4.05, 146.0)}
COLORS = {"Cu": "#f47230", "Al": "#257de0"}


def iso(metal):
    c11, c12, c44, a, _ = ELAST[metal]
    mu = (c11 - c12 + 3 * c44) / 5
    B = (c11 + 2 * c12) / 3
    nu = (3 * B - 2 * mu) / (2 * (3 * B + mu))
    return mu, nu, a


def rs(t, g0, A):
    return g0 * t * (A - np.log(t))


def low_angle_sets(rows):
    """[(metal, série, branche, b/a, t_max, [(t_rad, gamma)])] pour les ajustements de Read-Shockley."""
    out = []
    spec = {"stgb001": [("θ", lambda th: th, 1.0, 15), ("90°−θ", lambda th: 90 - th, 2 ** -0.5, 15)],
            "stgb110": [("θ", lambda th: th, 2 ** -0.5, 15), ("180°−θ", lambda th: 180 - th, 2 ** -0.5, 15)],
            "stgb111": [("θ", lambda th: th, 2 ** -0.5, 22)]}
    for metal in ("Cu", "Al"):
        for s, branches in spec.items():
            for name, f, ba, tmax in branches:
                pts = []
                for r in rows:
                    if r["metal"] == metal and r["serie"] == s:
                        t = f(float(r["angle"]))
                        if 0 < t <= tmax:
                            pts.append((np.radians(t), float(r["gamma_tschopp"] or r["gamma_calcule"])))      # énergies publiées, comme dans l'article
                if len(pts) >= 3:
                    out.append((metal, s, name, ba, tmax, sorted(pts)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=os.path.join(REV, "evaluation", "complet"))
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    E = list(csv.DictReader(open(os.path.join(REV, "energie_atomes", "energies_joints.csv"))))
    gam = {(r["metal"], r["serie"], int(r["numero"])): (float(r["angle"]), float(r["gamma_calcule"])) for r in E}

    # ---------------- (1) Read-Shockley ----------------
    print("(1) READ-SHOCKLEY aux faibles désorientations : gamma = gamma0 t (A - ln t)")
    print(f"  {'métal':5s} {'série':8s} {'branche':8s} {'n':>2s} {'gamma0 ajusté':>14s} {'gamma0 théorie':>15s} {'rapport':>7s} {'A':>6s}")
    fits, res1 = [], []
    for metal, s, name, ba, tmax, pts in low_angle_sets(E):
        t, g = np.array(pts).T
        try:
            (g0, A), _ = curve_fit(rs, t, g, p0=(g.max() / t.max(), 1.0), maxfev=20000)
        except RuntimeError:
            continue
        mu, nu, alat = iso(metal)
        g0_th = mu * GPA * (ba * alat) / (4 * np.pi * (1 - nu)) * EV_A2
        fits.append((metal, s, name, t, g, g0, A))
        res1.append(dict(metal=metal, serie=s, branche=name, n=len(t), gamma0_ajuste=round(g0, 1),
                         gamma0_theorie=round(g0_th, 1), rapport=round(g0 / g0_th, 3), A=round(A, 3)))
        print(f"  {metal:5s} {s:8s} {name:8s} {len(t):2d} {g0:11.1f} mJ/m² {g0_th:12.1f} mJ/m² {g0 / g0_th:7.3f} {A:6.3f}")
    write(res1, "read_shockley.csv")
    fig_rs(fits)

    # ---------------- (2) énergie par dislocation prédite ----------------
    dets = [d for d in csv.DictReader(open(os.path.join(a.eval, "detections.csv")))
            if d["methode"] == "reseau" and d["bruit"] == "aucun"]
    by = {}
    for d in dets:
        by.setdefault((d["metal"], d["serie"], int(d["numero"])), []).append(d)
    labs = {}
    for r in csv.DictReader(open(os.path.join(REV, "inventaire_dxa_v2", "etiquettes.csv"))):
        if r["fiable"] == "True":
            labs.setdefault((r["metal"], r["serie"], int(r["numero"])), []).append(r)
    # [110] : référence cristal près de 0° et 180° ; près de la macle COHÉRENTE Σ3 (111) (109,47°, joint [110] #19),
    # les défauts sont des secondaires et l'énergie de la macle elle-même est retirée : E_d = (gamma - gamma_Σ3) D.
    # Les [110] intermédiaires (sans dislocations isolées) sont exclus.
    twin = {m: v[1] for (m, s_, n), v in gam.items() if s_ == "stgb110" and abs(v[0] - 109.471) < 0.05}
    res2 = []
    for key, dd in by.items():
        if key not in gam:
            continue
        metal = key[0]
        th = gam[key][0]
        g_ref, ref = 0.0, "cristal"
        if key[1] == "stgb110":
            if 100.0 <= th <= 135.0 and metal in twin:
                g_ref, ref = twin[metal], "Σ3 cohérente"
            elif not (th <= 20.0 or th >= 160.0):
                continue
        mu, nu, alat = iso(metal)
        lx = float(dd[0]["lx_A"])
        b = float(np.sqrt(np.mean([float(d["bx_A"]) ** 2 + float(d["by_A"]) ** 2 + float(d["bz_A"]) ** 2 for d in dd])))
        D = lx / len(dd)
        K = mu * GPA * b * b / (4 * np.pi * (1 - nu))
        Ed = (gam[key][1] - g_ref) / EV_A2 * D
        rec = dict(metal=metal, serie=key[1], numero=key[2], angle=gam[key][0], reference=ref, gamma_ref=g_ref,
                   n_pred=len(dd), D_A=round(D, 3),
                   b_pred_A=round(b, 3), D_sur_b=round(D / b, 3), Ed_sur_K=round(Ed / K, 4))
        if key in labs:
            ll = labs[key]
            bd = float(np.sqrt(np.mean([float(r["bx_A"]) ** 2 + float(r["by_A"]) ** 2 + float(r["bz_A"]) ** 2 for r in ll])))
            rec.update(n_dxa=len(ll), b_dxa_A=round(bd, 3))
        res2.append(rec)
    write(res2, "energie_par_dislocation.csv")
    print("\n(2) ÉNERGIE PAR DISLOCATION PRÉDITE : E_d / K contre ln(D / b) (pente attendue 1, théorie isotrope)")
    print(f"  énergie de la macle cohérente Σ3 retirée en [110] 100-135° : " + ", ".join(f"{m} {v:.1f} mJ/m²" for m, v in twin.items()))
    fit2 = {}
    for metal in ("Cu", "Al"):
        for s in ("stgb001", "stgb110 cristal", "stgb110 Σ3 cohérente", "stgb111", "toutes"):
            ser = s.split()[0]
            sub = " ".join(s.split()[1:])
            rr = [r for r in res2 if r["metal"] == metal and (s == "toutes" or (r["serie"] == ser and (not sub or r["reference"] == sub)))
                  and r["D_sur_b"] >= 1.5]
            if len(rr) < 4:
                continue
            x = np.log([r["D_sur_b"] for r in rr])
            y = np.array([r["Ed_sur_K"] for r in rr])
            p, c = np.polyfit(x, y, 1)
            rcor = np.corrcoef(x, y)[0, 1]
            fit2[(metal, s)] = (p, c, rcor, len(rr))
            print(f"  {metal} {s:22s} n={len(rr):3d}  pente {p:5.2f}  ordonnée {c:6.2f}  r = {rcor:5.2f}")
    fig_ed(res2, fit2)

    # ---------------- (3) Cu / Al ----------------
    print("\n(3) Cu / Al AU MÊME ANGLE : familles prédites (réseau) et familles DXA quand elles diffèrent")
    res3 = []
    keys = sorted({(k[1], k[2]) for k in by} | {(k[1], k[2]) for k in labs})
    for s, n in keys:
        fam = {}
        for metal in ("Cu", "Al"):
            fp = sorted(d["famille"].split()[0] for d in by.get((metal, s, n), []))
            fd = sorted(r["famille"].split()[0] for r in labs.get((metal, s, n), []))
            fam[metal] = (fp, fd)
        cnt = lambda L: ", ".join(f"{x}×{L.count(x)}" for x in sorted(set(L))) or "-"
        same_p = cnt(fam["Cu"][0]) == cnt(fam["Al"][0])
        same_d = cnt(fam["Cu"][1]) == cnt(fam["Al"][1])
        ang = gam.get(("Cu", s, n), (np.nan,))[0]
        res3.append(dict(serie=s, numero=n, angle=ang, reseau_Cu=cnt(fam["Cu"][0]), reseau_Al=cnt(fam["Al"][0]),
                         dxa_Cu=cnt(fam["Cu"][1]), dxa_Al=cnt(fam["Al"][1]), meme_prediction=same_p, meme_dxa=same_d))
        if not (same_p and same_d):
            print(f"  {s} #{n:<3d} {ang:7.2f}°  réseau Cu [{cnt(fam['Cu'][0])}] / Al [{cnt(fam['Al'][0])}]   "
                  f"DXA Cu [{cnt(fam['Cu'][1])}] / Al [{cnt(fam['Al'][1])}]")
    write(res3, "cu_al.csv")
    both = [r for r in res3 if r["dxa_Cu"] != "-" and r["dxa_Al"] != "-"]
    print(f"  joints avec DXA dans les deux métaux : {len(both)} ; familles DXA identiques : "
          f"{sum(r['meme_dxa'] for r in both)} ; prédictions identiques : {sum(r['meme_prediction'] for r in both)}")
    print(f"\nRésultats dans {OUT}")


def write(rows, name):
    if rows:
        with open(os.path.join(OUT, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def fig_rs(fits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    series = [s for s in ("stgb001", "stgb110", "stgb111") if any(f[1] == s for f in fits)]
    if not series:
        return
    fig, axs = plt.subplots(1, len(series), figsize=(4.6 * len(series), 3.8), squeeze=False)
    for ax, s in zip(axs[0], series):
        for metal, ss, name, t, g, g0, A in fits:
            if ss != s:
                continue
            ls = "-" if name == "θ" else "--"
            tt = np.linspace(t.min() * 0.6, t.max() * 1.05, 100)
            ax.plot(np.degrees(t), g, "o", color=COLORS[metal], ms=6, mec="white", mew=1.2,
                    mfc=COLORS[metal] if name == "θ" else "white")
            ax.plot(np.degrees(tt), rs(tt, g0, A), ls, color=COLORS[metal], lw=2, label=f"{metal}, {name}")
        ax.set_title({"stgb001": "[001]", "stgb110": "[110]", "stgb111": "[111]"}[s])
        ax.set_xlabel("désorientation par rapport à la référence (°)")
        ax.grid(alpha=0.25, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    axs[0][0].set_ylabel("énergie du joint (mJ/m²)")
    fig.suptitle("Read–Shockley aux faibles désorientations (énergies recalculées = Tschopp)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "read_shockley.png"), dpi=200)
    plt.close(fig)


def fig_ed(res2, fit2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4.4))
    mk = {"stgb001": "o", "stgb110": "s", "stgb111": "^"}
    for r in res2:
        if r["D_sur_b"] >= 1.5:
            ax.plot(np.log(r["D_sur_b"]), r["Ed_sur_K"], mk[r["serie"]], color=COLORS[r["metal"]], ms=6, mec="white", mew=1)
    for (metal, s), (p, c, rcor, n) in fit2.items():
        if s == "toutes":
            x = np.linspace(np.log(1.5), max(np.log(r["D_sur_b"]) for r in res2 if r["metal"] == metal), 50)
            ax.plot(x, p * x + c, color=COLORS[metal], lw=2, label=f"{metal} : pente {p:.2f} (r = {rcor:.2f})")
    for s, m in mk.items():
        ax.plot([], [], m, color="0.4", label={"stgb001": "[001]", "stgb110": "[110]", "stgb111": "[111]"}[s])
    ax.set_xlabel("ln(D / b)   (D, b : espacement et |b| PRÉDITS par le réseau)")
    ax.set_ylabel("E_d / K   (E_d = γ D ; K = μ b² / 4π(1−ν))")
    ax.set_title("Énergie du joint par dislocation prédite (pente 1 attendue)", fontsize=10)
    ax.grid(alpha=0.25, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "energie_par_dislocation.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
