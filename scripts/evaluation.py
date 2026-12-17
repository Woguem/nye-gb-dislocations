"""
Révision article 1 -- Évaluation du nouveau réseau sur toute la base de Tschopp (cartes complètes).

Pour chaque joint (rôles test, gabarit et nye_invalide, comptés séparément) :
  - réseau (ensemble des modèles trouvés) appliqué à la carte complète, bord périodique en x ;
  - méthodes simples B1 (maxima locaux) et B2 (composantes connexes) sur ||alpha_i3||, sur les MÊMES cartes ;
  - appariement hongrois avec les étiquettes DXA (rayon 2,5 Å, périodique en x) ;
  - bruit : aucun, blanc, corrélé (vus à l'entraînement) et rayures (JAMAIS vu), à plusieurs niveaux.

Sorties dans revision_article1/evaluation/ :
  par_joint.csv    une ligne par (joint, méthode, bruit, niveau)
  resume.csv       totaux par rôle, série, méthode, bruit, niveau
  figures/         carte de chaque joint (sans bruit) : DXA, réseau (famille), B1, B2

Usage (depuis revision_article1/) :
  python3 -u evaluation.py                          tous les modèles c9_g*.pt (ensemble)
  python3 -u evaluation.py --modeles "unet_c9_g0.pt"
  python3 -u evaluation.py --sans-bruit             seulement les cartes propres (rapide)
"""
import argparse
import csv
import json
import glob
import os
import time

import numpy as np
from scipy.ndimage import gaussian_filter, label as cc_label, maximum_filter

import entrainement as en
import jeu_entrainement as je

OUT = os.path.join(je.REV, "evaluation")
BAND_EVAL = 25.0                      # Å : on ne compte que |y - y_gb| < 25 Å (comme l'inventaire DXA)
PAD_X = 48                            # px de bord périodique de chaque côté
NOISES = [("blanc", (0.1, 0.2, 0.3, 0.5)), ("correle", (0.1, 0.2, 0.3, 0.5)), ("rayures", (0.1, 0.2, 0.3, 0.5))]
B1_SIGMA, B1_REL, B1_DMIN = 1.0, 0.3, 3
B2_REL = 0.5
NOISE_SEED = 0
NYE_SIGN = -1.0                       # relu dans jeu_entrainement/meta.json
MATCH_R = en.MATCH_R                  # Å ; modifiable par --rayon


# ============================================================
# Réseau
# ============================================================
class Ensemble:
    def __init__(self, paths):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        self.torch = torch
        UNet, _ = en.build((torch, nn, F))
        self.nets, self.cfg = [], None
        for p in paths:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            c = ck["config"]
            if self.cfg is not None and c["canaux_idx"] != self.cfg["canaux_idx"]:
                raise RuntimeError(f"{p} : canaux différents des autres modèles")
            self.cfg = c
            net = UNet(len(c["canaux_idx"]), c["base"])
            net.load_state_dict(ck["etat"])
            net.eval()
            self.nets.append(net)
            print(f"  modèle {os.path.basename(p)} (époque {ck['epoque']}, F1 val {ck['validation']['f1']:.3f})")
        self.scale = float(self.cfg["echelle"])
        self.ch = self.cfg["canaux_idx"]
        seuils = [torch.load(p, map_location="cpu", weights_only=False)["config"].get("seuil", en.PEAK_THR) for p in paths]
        en.PEAK_THR = float(np.mean(seuils))
        print(f"  seuil de détection : {en.PEAK_THR:.2f} (choisi sur la validation ; 0,30 si absent)")

    def __call__(self, Mn):
        """Mn : (9, nx, ny) déjà normalisée. Renvoie heat (7, nx, ny), b (3, nx, ny), moyennes sur l'ensemble."""
        torch = self.torch
        X = Mn[self.ch]
        nx, ny = X.shape[1:]
        X = np.pad(X, ((0, 0), (PAD_X, PAD_X), (0, 0)), mode="wrap")
        py = (-ny) % 8 + 16
        X = np.pad(X, ((0, 0), (0, 0), (py // 2, py - py // 2)), mode="edge")
        px = (-X.shape[1]) % 8
        X = np.pad(X, ((0, 0), (0, px), (0, 0)), mode="wrap")
        with torch.no_grad():
            x = torch.from_numpy(X[None].astype(np.float32))
            H = B = 0
            for net in self.nets:
                h, b = net(x)
                H = H + torch.sigmoid(h)[0].numpy()
                B = B + b[0].numpy()
        H, B = H / len(self.nets), B / len(self.nets)
        s = (slice(None), slice(PAD_X, PAD_X + nx), slice(py // 2, py // 2 + ny))
        return H[s], B[s]


# ============================================================
# Méthodes simples (positions seulement)
# ============================================================
def norm_i3(M):
    return np.sqrt(M[2] ** 2 + M[5] ** 2 + M[8] ** 2)


def baseline_b1(N):
    S = gaussian_filter(N, B1_SIGMA, mode=("wrap", "nearest"))
    w = 2 * B1_DMIN + 1
    pk = (S == maximum_filter(S, size=w, mode=("wrap", "nearest"))) & (S > B1_REL * S.max())
    return [(float(i), float(k)) for i, k in zip(*np.nonzero(pk))]


def baseline_b2(N):
    """Composantes connexes au-dessus de 0,5 x max, recollées à travers le bord périodique en x."""
    nx = N.shape[0]
    m = N > B2_REL * N.max()
    lab, n = cc_label(m)
    parent = list(range(n + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for k in range(N.shape[1]):
        a, b = lab[0, k], lab[-1, k]
        if a and b:
            parent[find(a)] = find(b)
    out = []
    roots = {}
    for i, k in zip(*np.nonzero(lab)):
        roots.setdefault(find(lab[i, k]), []).append((i, k, N[i, k]))
    for pts in roots.values():
        P = np.array(pts)
        ang = 2 * np.pi * P[:, 0] / nx
        w = P[:, 2] / P[:, 2].sum()
        xi = (np.angle((w * np.exp(1j * ang)).sum()) % (2 * np.pi)) * nx / (2 * np.pi)
        out.append((float(xi), float((w * P[:, 1]).sum())))
    return out


FAMILY_NORMS = {"stair-rod 1/6<110>": 0.2357, "Hirth 1/3<100>": 0.3333, "Shockley 1/6<112>": 0.4082,
                "paire Shockley 1/3<110>": 0.4714, "Frank 1/3<111>": 0.5774, "parfaite 1/2<110>": 0.7071, "a<100>": 1.0}
FAMILY_TOL = 0.05


def integral_b(j, Mphys, dets_px, sign):
    """Méthode simple complète : b = intégrale de alpha_i3 dans la cellule de Voronoï de chaque détection
    (bande +-6 Å autour de la détection), famille = la plus proche sur |b|/a (sinon -1)."""
    if not dets_px:
        return []
    X, Y = np.meshgrid(j.x, j.y, indexing="ij")
    P = np.array([[(j.x[0] + d[0] * j.dx) % j.lx, j.y[0] + d[1] * j.dy] for d in dets_px])
    ddx = (X[..., None] - P[:, 0] + j.lx / 2) % j.lx - j.lx / 2
    near = np.argmin(np.hypot(ddx, Y[..., None] - P[:, 1]), axis=-1)
    norms = np.array(list(FAMILY_NORMS.values()))
    out = []
    for k, d in enumerate(dets_px):
        m = (near == k) & (np.abs(Y - P[k, 1]) < je.VORONOI_HALF)
        b = sign * Mphys[[2, 5, 8]][:, m].sum(axis=1) * j.dx * j.dy
        q = np.linalg.norm(b) / j.alat
        f = int(np.argmin(np.abs(norms - q)))
        fam = je.FAMILIES.index(list(FAMILY_NORMS)[f]) if abs(norms[f] - q) <= FAMILY_TOL else -1
        out.append((d[0], d[1], fam, 1.0, b))
    return out


# ============================================================
# Évaluation d'un joint
# ============================================================
def evaluate(j, dets_px, with_family):
    """dets_px : [(px, py, fam, score, b)] ou [(px, py)] dans la carte. Renvoie un dict de compteurs."""
    to_A = lambda px, py: ((j.x[0] + px * j.dx) % j.lx, j.y[0] + py * j.dy)
    in_band = lambda y: abs(y - j.y_gb) < BAND_EVAL
    dets = []
    for d in dets_px:
        x, y = to_A(d[0], d[1])
        if in_band(y):
            dets.append((x, y, d[2] if with_family else -1, 1.0, d[4] if with_family else None))
    good = [(l["x"], l["y"], l["fam"], l["b"]) for l in j.labels if l["ok"] and in_band(l["y"])]
    bad = [(l["x"], l["y"]) for l in j.labels if not l["ok"]]
    dx = lambda a, b: (a - b + j.lx / 2) % j.lx - j.lx / 2
    dets = [d for d in dets if not any(np.hypot(dx(d[0], x), d[1] - y) <= je.IGNORE_R for x, y in bad)]
    m = en.match(dets, good, MATCH_R, periodic_x=j.lx)
    tp = len(m)
    r = dict(tp=tp, fp=len(dets) - tp, fn=len(good) - tp, n_dxa=len(good),
             fam_ok=0, derr=[], berr=[], b_signe_ok=0)
    for i, k in m:
        r["derr"].append(float(np.hypot(dx(dets[i][0], good[k][0]), dets[i][1] - good[k][1])))
        if with_family:
            r["fam_ok"] += int(dets[i][2] == good[k][2])
            r["berr"].append(float(np.linalg.norm(dets[i][4] - good[k][3])))
            r["b_signe_ok"] += int(float(dets[i][4] @ good[k][3]) > 0)
    return r


def row_from(r, base):
    tp, fp, fn = r["tp"], r["fp"], r["fn"]
    p = tp / (tp + fp) if tp + fp else np.nan
    rc = tp / (tp + fn) if tp + fn else np.nan
    return dict(base, n_dxa=r["n_dxa"], vp=tp, fp=fp, fn=fn, precision=p, rappel=rc,
                famille=r["fam_ok"] / tp if tp and r["berr"] else np.nan,
                erreur_position_A=float(np.median(r["derr"])) if r["derr"] else np.nan,
                erreur_b_A=float(np.median(r["berr"])) if r["berr"] else np.nan,
                b_signe=r["b_signe_ok"] / tp if tp and r["berr"] else np.nan,
                _derr=r["derr"], _berr=r["berr"], _fam=r["fam_ok"], _bs=r["b_signe_ok"])


def summarize(rows, keys):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for g, rr in sorted(groups.items(), key=lambda t: tuple(str(v) for v in t[0])):
        tp, fp, fn = (sum(r[k] for r in rr) for k in ("vp", "fp", "fn"))
        p = tp / (tp + fp) if tp + fp else np.nan
        rc = tp / (tp + fn) if tp + fn else np.nan
        d = sum((r["_derr"] for r in rr), [])
        b = sum((r["_berr"] for r in rr), [])
        out.append(dict(zip(keys, g), joints=len(rr), n_dxa=sum(r["n_dxa"] for r in rr), vp=tp, fp=fp, fn=fn,
                        precision=round(p, 4), rappel=round(rc, 4),
                        f1=round(2 * p * rc / (p + rc), 4) if tp else 0.0,
                        famille=round(sum(r["_fam"] for r in rr) / tp, 4) if tp and b else "",
                        b_signe=round(sum(r["_bs"] for r in rr) / tp, 4) if tp and b else "",
                        erreur_position_A=round(float(np.median(d)), 3) if d else "",
                        erreur_b_A=round(float(np.median(b)), 3) if b else ""))
    return out


# ============================================================
# Figures
# ============================================================
COLORS = ["#257de0", "#f47230", "#00b894", "#8e44ad", "#c0392b", "#2c3e50", "#d4a017"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]


def figure(j, net_dets, b1, b2, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    N = norm_i3(j.M)
    sel = np.abs(j.y - j.y_gb) < BAND_EVAL
    ext = (j.x[0], j.x[0] + j.lx, j.y[sel][0], j.y[sel][-1])
    w = min(16, max(6, 0.12 * j.lx + 2))
    fig, ax = plt.subplots(figsize=(w, 3.6))
    ax.imshow(N[:, sel].T, origin="lower", cmap="gray_r", extent=ext, aspect="equal")
    toA = lambda d: ((j.x[0] + d[0] * j.dx) % j.lx, j.y[0] + d[1] * j.dy)
    for l in j.labels:
        if abs(l["y"] - j.y_gb) < BAND_EVAL:
            ax.plot(l["x"], l["y"], "o", mfc="none", mec="k" if l["ok"] else "0.6", ms=14, mew=1.2)
    for d in b1:
        ax.plot(*toA(d), "+", color="#1f77b4", ms=7, mew=1.2)
    for d in b2:
        ax.plot(*toA(d), "x", color="darkviolet", ms=7, mew=1.2)
    for d in net_dets:
        x, y = toA(d)
        ax.plot(x, y, MARKERS[d[2]], color=COLORS[d[2]], ms=6)
        ax.annotate("", xy=(x + 1.5 * d[4][0], y + 1.5 * d[4][1]), xytext=(x, y),
                    arrowprops=dict(arrowstyle="->", color=COLORS[d[2]], lw=1))
    h = [Line2D([], [], ls="", marker="o", mfc="none", mec="k", ms=10, label="DXA (fiable)"),
         Line2D([], [], ls="", marker="o", mfc="none", mec="0.6", ms=10, label="DXA (non fiable)"),
         Line2D([], [], ls="", marker="+", color="#1f77b4", label="B1"),
         Line2D([], [], ls="", marker="x", color="darkviolet", label="B2")]
    h += [Line2D([], [], ls="", marker=MARKERS[k], color=COLORS[k], label=je.FAMILIES[k]) for k in range(len(je.FAMILIES))]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7, frameon=False)
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")
    ax.set_title(f"{j.tag}  |  ||alpha_i3||, réseau (famille, flèche = b dans le plan x1,5)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def expected_001(theta_deg, lx, alat):
    """Référence cristallographique [001] (formule de Frank) : nombre attendu = lx * 2 sin(theta_ref/2) / |b|.
    theta <= 45° : référence = cristal, b = a<100>, theta_ref = theta (= k dislocations par période (h k 0)).
    theta  > 45° : référence = cristal tourné de 90°, b = a/2<110>, theta_ref = 90° - theta
                   (comme les a/2<110> trouvées par DXA de 63 à 84°)."""
    if theta_deg <= 45.0:
        return lx * 2 * np.sin(np.radians(theta_deg) / 2) / alat, "a<100>"
    return lx * 2 * np.sin(np.radians(90.0 - theta_deg) / 2) / (alat / np.sqrt(2)), "parfaite 1/2<110>"


# ------------------------------------------------------------
# Références cristallographiques [110] et [111] (fixées AVANT de regarder les sorties)
# ------------------------------------------------------------
SQ = {"stgb110": 2, "stgb111": 3}           # tan(theta/2) = sqrt(q) m / n ; Sigma = n^2 + q m^2 (réduit)


def csl_list(series, nmax=12):
    """[(theta, Sigma)] des joints CSL de flexion symétrique autour de [110] ou [111], 0 < theta <= 180."""
    from math import gcd
    q = SQ[series]
    out = {(0.0, 1), (180.0, 1)} if series == "stgb110" else {(0.0, 1), (120.0, 1)}
    for m in range(1, nmax + 1):
        for n in range(1, 3 * nmax + 1):
            if gcd(m, n) != 1:
                continue
            th = float(np.degrees(2 * np.arctan(np.sqrt(q) * m / n)))
            sig = n * n + q * m * m
            while sig % 2 == 0 and q == 2:
                sig //= 2
            while sig % 4 == 0 and q == 3:
                sig //= 4
            if sig <= 99:
                out.add((round(th, 3), sig))
    return sorted(out)


def sigma_of(series, theta, tol=0.1):
    best = min(csl_list(series), key=lambda t: abs(t[0] - theta))
    return best[1] if abs(best[0] - theta) < tol else None


def nearest_csl(series, theta, sigmas):
    c = [t for t in csl_list(series) if t[1] in sigmas]
    return min(c, key=lambda t: abs(t[0] - theta))


def references_report(js, dets):
    """[110] et [111] : contenu de Burgers par longueur |somme des b| / lx prédit par trois descriptions,
    comparé à DXA, au réseau et à B1+intégrale. Les références sont fixées à l'avance :
      cristal : Frank par rapport au cristal (désorientation minimale) ;
      Σ3      : secondaires par rapport à la macle Σ3 la plus proche (la seule autre référence que DXA sait utiliser) ;
      ΣN      : secondaires par rapport au joint CSL de faible Σ le plus proche ([110] : Σ9, Σ11 ; [111] : Σ7).
    Les joints AVEC lignes DXA montrent quelle description DXA applique ; on regarde ensuite le réseau."""
    other = {"stgb110": (9, 11), "stgb111": (7,)}
    rows = []
    for j in sorted(js, key=lambda j: (j.series, float(j.angle or 0), j.metal)):
        if j.series not in SQ:
            continue
        th = float(j.angle)
        th_c = min(th, 180 - th) if j.series == "stgb110" else min(th, 120 - th)
        t3 = nearest_csl(j.series, th, (3,))[0]
        tn, sn = nearest_csl(j.series, th, other[j.series])
        f = {"cristal": 2 * np.sin(np.radians(th_c) / 2), "Σ3": 2 * np.sin(np.radians(abs(th - t3)) / 2),
             f"Σ{sn}": 2 * np.sin(np.radians(abs(th - tn)) / 2)}
        sig = sigma_of(j.series, th)

        def content(bs):
            bs = [b for b in bs if b is not None and np.all(np.isfinite(b))]
            return float(np.linalg.norm(np.sum(bs, axis=0))) / j.lx if bs else 0.0
        dd = [d for d in dets if d["metal"] == j.metal and d["serie"] == j.series and d["numero"] == j.num
              and d["bruit"] == "aucun"]
        bn = [np.array([d["bx_A"], d["by_A"], d["bz_A"]]) for d in dd if d["methode"] == "reseau"]
        bi = [np.array([d["bx_A"], d["by_A"], d["bz_A"]]) for d in dd if d["methode"] == "B1+integrale"]
        bd = [l["b"] for l in j.labels if l["ok"] and abs(l["y"] - j.y_gb) < BAND_EVAL]
        c_n, c_i, c_d = content(bn), content(bi), (content(bd) if j.labels else None)

        def verdict(c):
            if c is None:
                return "-"
            err = {k: abs(c - v) / max(v, 0.05) for k, v in f.items()}
            k = min(err, key=err.get)
            return k if err[k] <= 0.25 else "aucune"
        rows.append((j, th, sig, f, sn, c_d, c_n, c_i, len(bn), verdict(c_d), verdict(c_n), verdict(c_i)))
    if not rows:
        return
    print("\n[110] ET [111] : CONTENU DE BURGERS PAR LONGUEUR |Σb|/lx, selon trois descriptions fixées à l'avance")
    print("  cristal = Frank / cristal ; Σ3 = secondaires / macle Σ3 la plus proche ; ΣN = secondaires / Σ9, Σ11 ([110]) ou Σ7 ([111]).")
    print("  Verdict = description la plus proche (écart relatif <= 25 %), sinon « aucune ».")
    print(f"  {'joint':18s} {'rôle':8s} {'angle':>7s} {'Σ':>4s} | {'cristal':>7s} {'Σ3':>6s} {'ΣN':>11s} | "
          f"{'DXA':>6s} {'réseau':>6s} {'B1+int':>6s} | {'n rés.':>6s}  verdict DXA / réseau / B1+int")
    for j, th, sig, f, sn, cd, cn, ci, nn, vd, vn, vi in rows:
        fv = list(f.values())
        print(f"  {j.tag:18s} {j.role[:8]:8s} {th:7.2f} {sig if sig else '-':>4} | {fv[0]:7.3f} {fv[1]:6.3f} "
              f"{'Σ%d %.3f' % (sn, fv[2]):>11s} | {('%.3f' % cd) if cd is not None else '-':>6s} {cn:6.3f} {ci:6.3f} | "
              f"{nn:6d}  {vd} / {vn} / {vi}")


def no_dxa_report(js, dets):
    if not js:
        return
    print(f"\nJOINTS DE TEST SANS LIGNE DXA ({len(js)}) : pas comptés dans P/R/F1 (absence de ligne DXA "
          f"n'est pas absence de dislocation)")
    print(f"  {'joint':18s} {'angle':>7s} {'attendu':>8s} {'réseau':>6s} {'B1':>4s} {'B2':>4s}   "
          f"{'réseau: fam. attendue, |b|/a':>29s}   {'B1+int: |b|/a':>13s}")
    tot = {}
    for j in sorted(js, key=lambda j: (j.series, float(j.angle or 0), j.metal)):
        dd = [d for d in dets if d["metal"] == j.metal and d["serie"] == j.series and d["numero"] == j.num
              and d["bruit"] == "aucun"]
        n = {m: sum(1 for d in dd if d["methode"] == m) for m in ("reseau", "B1+integrale", "B2")}
        exp, efam = "", None
        if j.series == "stgb001":
            e, efam = expected_001(float(j.angle), j.lx, j.alat)
            exp = f"{e:.1f}"
            for m in n:
                t = tot.setdefault(m, [0, 0])
                t[0] += int(abs(n[m] - e) < 0.5)
                t[1] += 1
        rn = [d for d in dd if d["methode"] == "reseau"]
        ri = [d for d in dd if d["methode"] == "B1+integrale"]
        if rn and efam:
            fa = f"{efam.split()[0]} {sum(d['famille'] == efam for d in rn)}/{len(rn)}, {np.median([d['norme_b_sur_a'] for d in rn]):.2f}"
        elif rn:
            fams = {}
            for d in rn:
                fams[d["famille"].split()[0]] = fams.get(d["famille"].split()[0], 0) + 1
            top = max(fams, key=fams.get)
            fa = f"{top} {fams[top]}/{len(rn)}, {np.median([d['norme_b_sur_a'] for d in rn]):.2f}"
        else:
            fa = "-"
        fi = f"{np.median([d['norme_b_sur_a'] for d in ri]):.2f}" if ri else "-"
        print(f"  {j.tag:18s} {j.angle:>7s} {exp:>8s} {n['reseau']:6d} {n['B1+integrale']:4d} {n['B2']:4d}   {fa:>21s}   {fi:>13s}")
    if tot:
        print("  [001] : joints où le nombre trouvé = nombre cristallographique attendu : "
              + "  ".join(f"{'B1' if m == 'B1+integrale' else m} {v[0]}/{v[1]}" for m, v in tot.items()))


# ============================================================
# Main
# ============================================================
def load_joints():
    """TOUS les joints de l'inventaire (joints.csv), y compris ceux sans aucune ligne DXA :
    sur ceux-là, toute détection est un faux positif."""
    groups = {}
    for r in je.read_labels():
        groups.setdefault((r["metal"], r["serie"], int(r["numero"])), []).append(r)
    out = []
    with open(os.path.join(os.path.dirname(je.LABELS), "joints.csv")) as fh:
        for r in csv.DictReader(fh):
            m, s, n = r["metal"], r["serie"], int(r["numero"])
            if not os.path.exists(os.path.join(je.NYE, f"{m}_{s}_{n}.npz")):
                continue
            j = je.Joint(m, s, n, groups.get((m, s, n), []))
            j.role, j.angle, j.series, j.num = r["role"], r["angle"], s, n
            out.append(j)
    return out


def main(predict=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--modeles", default="unet_c9_g*.pt")
    ap.add_argument("--sans-bruit", action="store_true")
    ap.add_argument("--sans-figures", action="store_true")
    ap.add_argument("--sortie", default=OUT)
    ap.add_argument("--rayon", type=float, default=en.MATCH_R, help="rayon d'appariement (Å)")
    a = ap.parse_args()
    global MATCH_R
    MATCH_R = a.rayon
    os.makedirs(os.path.join(a.sortie, "figures"), exist_ok=True)

    if predict is None:
        paths = sorted(p for p in glob.glob(os.path.join(en.OUT, a.modeles)) if "_essai" not in p)
        if not paths:
            raise SystemExit(f"aucun modèle {a.modeles} dans {en.OUT}")
        print(f"Ensemble de {len(paths)} modèle(s) :")
        predict = Ensemble(paths)
    scale = predict.scale
    global NYE_SIGN
    with open(os.path.join(je.OUT, "meta.json")) as fh:
        NYE_SIGN = float(json.load(fh)["nye_sign"])
    joints = load_joints()
    print(f"{len(joints)} joints ; rôles : "
          + ", ".join(f"{r}={sum(j.role == r for j in joints)}" for r in ("test", "gabarit", "nye_invalide")))

    conds = [("aucun", 0.0)] + ([] if a.sans_bruit else [(k, lv) for k, lvs in NOISES for lv in lvs])
    rows, dets_all = [], []
    t0 = time.time()
    for ij, j in enumerate(joints):
        Mn = j.M / scale
        amp = float(np.percentile(np.abs(Mn[:, :, np.abs(j.y - j.y_gb) < 20]), 99.5))
        for kind, lv in conds:
            if kind == "aucun":
                X = Mn
            else:
                rng = np.random.default_rng([NOISE_SEED, ij, [n for n, _ in NOISES].index(kind), int(round(lv * 100))])
                X = Mn + je.noise_field(rng, Mn.shape, kind, lv, amp)
            H, B = predict(X)
            dn = en.decode(H, B)
            N = norm_i3(X)
            d1, d2 = baseline_b1(N), baseline_b2(N)
            ref = "dxa" if j.labels else ("cristallo_001" if j.series == "stgb001" else "aucune")
            base = dict(metal=j.metal, serie=j.series, numero=j.num, angle=j.angle, role=j.role, reference=ref,
                        bruit=kind, niveau=lv)
            di = integral_b(j, X * scale, d1, NYE_SIGN)
            rows.append(row_from(evaluate(j, dn, True), dict(base, methode="reseau")))
            rows.append(row_from(evaluate(j, [(x, y) for x, y in d1], False), dict(base, methode="B1")))
            rows.append(row_from(evaluate(j, [(x, y) for x, y in d2], False), dict(base, methode="B2")))
            rows.append(row_from(evaluate(j, di, True), dict(base, methode="B1+integrale")))
            if True:                       # toutes les conditions (l'analyse des grands angles en a besoin)
                for meth, dd in (("reseau", dn), ("B1+integrale", di), ("B2", [(x, y, -1, 1.0, None) for x, y in d2])):
                    for d in dd:
                        x, y = (j.x[0] + d[0] * j.dx) % j.lx, j.y[0] + d[1] * j.dy
                        if abs(y - j.y_gb) >= BAND_EVAL:
                            continue
                        b = d[4] if d[4] is not None else np.full(3, np.nan)
                        dets_all.append(dict(base, methode=meth, x_A=round(x, 3), y_A=round(y, 3), lx_A=round(j.lx, 3),
                                             y_joint_A=round(j.y_gb, 3), alat=j.alat,
                                             famille=je.FAMILIES[d[2]] if d[2] >= 0 else "", bx_A=round(float(b[0]), 4),
                                             by_A=round(float(b[1]), 4), bz_A=round(float(b[2]), 4),
                                             norme_b_sur_a=round(float(np.linalg.norm(b)) / j.alat, 4)))
            if kind == "aucun" and not a.sans_figures:
                figure(j, dn, d1, d2, os.path.join(a.sortie, "figures", f"{j.tag}.png"))
        r0 = [r for r in rows if r["metal"] == j.metal and r["serie"] == j.series and r["numero"] == j.num
              and r["bruit"] == "aucun"]
        txt = "  ".join(f"{r['methode']} {r['vp']}/{r['n_dxa']} fp={r['fp']}" for r in r0)
        print(f"[{ij + 1:3d}/{len(joints)}] {j.tag:18s} {j.role:12s} {txt}  ({time.time() - t0:.0f} s)", flush=True)

    pub = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    with open(os.path.join(a.sortie, "par_joint.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pub[0]))
        w.writeheader()
        w.writerows(pub)
    with open(os.path.join(a.sortie, "detections.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dets_all[0]) if dets_all else ["vide"])
        w.writeheader()
        w.writerows(dets_all)
    dxa_rows = [r for r in rows if r["reference"] == "dxa"]
    summ = summarize(dxa_rows, ["role", "serie", "methode", "bruit", "niveau"]) + \
        summarize(dxa_rows, ["role", "methode", "bruit", "niveau"])
    keys = []
    for s in summ:
        keys += [k for k in s if k not in keys]
    with open(os.path.join(a.sortie, "resume.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(summ)

    no_dxa_report([j for j in joints if j.role == "test" and not j.labels], dets_all)
    references_report([j for j in joints if j.role in ("test", "gabarit")], dets_all)
    print(f"\nRayon d'appariement : {MATCH_R} Å")
    print("  (B1+integrale = B1 + b intégré du Nye + famille lue sur |b| : mêmes positions que B1)")
    print("\nTEST, sans bruit, joints AVEC lignes DXA (jamais vus) :")
    print(f"  {'série':8s} {'méthode':12s} {'n DXA':>5s} {'P':>6s} {'R':>6s} {'F1':>6s} {'famille':>8s} {'pos Å':>6s} {'|Δb| Å':>7s} {'signe b':>8s}")
    for s in summ:
        if s.get("role") == "test" and s["bruit"] == "aucun":
            print(f"  {s.get('serie', 'TOUT'):8s} {s['methode']:12s} {s['n_dxa']:5d} {s['precision']:6.3f} {s['rappel']:6.3f} "
                  f"{s['f1']:6.3f} {str(s['famille']):>8s} {str(s['erreur_position_A']):>6s} {str(s['erreur_b_A']):>7s} {str(s['b_signe']):>8s}")
    if not a.sans_bruit:
        print("\nTEST, toutes séries, F1 selon le bruit (rayures = jamais vu à l'entraînement) :")
        for kind, lvs in NOISES:
            for lv in lvs:
                f = {s["methode"]: s["f1"] for s in summ if s.get("role") == "test" and "serie" not in s
                     and s["bruit"] == kind and s["niveau"] == lv}
                print(f"  {kind:8s} {lv:4.2f}   réseau {f.get('reseau', 0):.3f}   B1 {f.get('B1', 0):.3f}   B2 {f.get('B2', 0):.3f}")
        print("\nTEST, famille juste et |Δb| (médiane, Å) selon le bruit : réseau | B1+intégrale")
        for kind, lvs in [("aucun", (0.0,))] + NOISES:
            for lv in lvs:
                g = {s["methode"]: s for s in summ if s.get("role") == "test" and "serie" not in s
                     and s["bruit"] == kind and s["niveau"] == lv}
                r_, b_ = g.get("reseau", {}), g.get("B1+integrale", {})
                print(f"  {kind:8s} {lv:4.2f}   famille {r_.get('famille', '')!s:>6s} | {b_.get('famille', '')!s:>6s}"
                      f"   |Δb| {r_.get('erreur_b_A', '')!s:>6s} | {b_.get('erreur_b_A', '')!s:>6s}")
    print(f"\nRésultats dans {a.sortie}")


if __name__ == "__main__":
    main()
