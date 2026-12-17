"""
Révision article 1 -- Indicateurs de fiabilité des prédictions du réseau, avec ou sans référence.

Pour chaque joint (toutes séries), à partir des détections du réseau enregistrées par evaluation.py :
  stabilité   S10, S20 : part des détections sans bruit retrouvées (même famille, à 1,5 Å) avec 10 / 20 % de bruit
                         (moyenne sur blanc, corrélé et rayures)
  Cu/Al       : accord des prédictions entre les deux métaux au même angle (positions en unités de a, familles)
  périodicité : plus grand nombre k de répétitions exactes du motif le long du joint, et défauts par répétition
  familles    : part des détections dont |b| prédit est compatible avec la famille prédite (à 0,07 a)
  contenu     : |Σb|/lx comparé aux descriptions fixées à l'avance (cristal ; Σ3 ; Σ9/Σ11 ou Σ7 ; [001] : 90° − θ)

Les joints AVEC référence (lignes DXA, ou [001] avec la formule de Frank) servent à calibrer : on vérifie que
« fiable » selon ces indicateurs va avec « juste » selon la référence. Les joints SANS référence sont décrits.
Seuils déclarés à l'avance : signature fiable si S20 >= 0,8, Cu/Al >= 0,7 et familles >= 0,8.

Usage (depuis revision_article1/, après une évaluation AVEC bruit) :
  python3 -u analyse_grands_angles.py --eval evaluation/complet
Sorties : <eval>/grands_angles/synthese.csv et figures/<joint>.png
"""
import argparse
import csv
import os

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

import evaluation as ev
import jeu_entrainement as je

R_MATCH = 1.5            # Å
E_DIR = os.path.join(je.REV, "energie_atomes")
E_HALF = 6.0             # Å : bande autour du joint pour le profil d'énergie
E_BIN = 0.5              # Å
E_PROM = 0.15            # proéminence minimale d'un pic (fraction de max - min du profil)
E_MATCH = 2.0            # Å : un défaut « tombe sur un pic » à moins de 2 Å (le long du joint)
E_CORE = 1.5             # Å : lissage « à l'échelle du cœur » (analyse de sensibilité : fusionne les doublets
                         #     d'un cœur dissocié ; choisi APRÈS avoir vu Cu [110] 153°, à déclarer comme tel)
THR = dict(S20=0.8, cual=0.7, fam=0.8)
FAM_NORM = ev.FAMILY_NORMS


def load(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def pts(dd):
    return [(float(d["x_A"]), float(d["y_A"]), d["famille"], np.array([float(d["bx_A"]), float(d["by_A"]), float(d["bz_A"])]))
            for d in dd]


def matched(A, B, lx, r=R_MATCH, same_family=True, metric=None):
    """Nombre de paires (hongrois) à moins de r ; périodique en x."""
    if not A or not B:
        return 0
    if metric is None:
        dx = np.array([[(a[0] - b[0] + lx / 2) % lx - lx / 2 for b in B] for a in A])
        dy = np.array([[a[1] - b[1] for b in B] for a in A])
        C = np.hypot(dx, dy)
    else:
        C = metric(A, B)
    if same_family:
        C = np.where(np.array([[a[2] == b[2] for b in B] for a in A]), C, 1e6)
    r_, c_ = linear_sum_assignment(np.where(C <= r, C, 1e6))
    return int(sum(C[i, k] <= r for i, k in zip(r_, c_)))


def periodicity(P, lx):
    """Plus grand k <= 8 tel que le motif translaté de lx/k retombe sur lui-même (>= 90 %, même famille)."""
    best = 1
    for k in range(2, 9):
        if len(P) % k:
            continue
        Q = [((p[0] + lx / k) % lx, p[1], p[2], p[3]) for p in P]
        if matched(P, Q, lx) >= 0.9 * len(P):
            best = k
    return best


def energy_profile(tag, lx_map):
    """Profil d'excès d'énergie le long du joint (eV/Å, atomes à moins de E_HALF du joint), périodique,
    étendu à la longueur de la carte de Nye ; pics (positions x, Å)."""
    f = os.path.join(E_DIR, f"{tag}.npz")
    if not os.path.exists(f):
        return None, None, []
    z = np.load(f)
    pos, dE, y_gb, lx0 = z["pos"], z["dE"], float(z["y_gb"]), float(z["lx"])
    sel = np.abs(pos[:, 1] - y_gb) < E_HALF
    nb = max(8, int(round(lx0 / E_BIN)))
    h, _ = np.histogram(np.mod(pos[sel, 0], lx0), bins=nb, range=(0, lx0), weights=dE[sel])
    raw = h / (lx0 / nb)
    prof = gaussian_filter1d(raw, 1.0, mode="wrap")
    core = gaussian_filter1d(raw, E_CORE / (lx0 / nb), mode="wrap")
    rep_ = max(1, int(round(lx_map / lx0))) if np.isfinite(lx_map) else 1
    prof, core = np.tile(prof, rep_), np.tile(core, rep_)
    xs = (np.arange(len(prof)) + 0.5) * lx0 / nb
    t = np.concatenate([prof, prof, prof])
    pk, _ = find_peaks(t, prominence=E_PROM * (prof.max() - prof.min() + 1e-12), distance=max(1, int(2.0 / (lx0 / nb))))
    pk = pk[(pk >= len(prof)) & (pk < 2 * len(prof))] - len(prof)
    energy_profile.core = core
    return xs, prof, list(xs[pk])


def cu_al_agreement(P, lx, yj, alat, Q, lo, yo, ao):
    """Accord des motifs Cu et Al au même angle, positions en unités de a, ramenées à la plus petite période commune ;
    meilleur décalage le long du joint et miroir éventuel (les origines des boîtes diffèrent d'un métal à l'autre)."""
    if not P or not Q:
        return np.nan
    La, Lb = lx / alat, lo / ao
    per = min(La, Lb)
    if abs(max(La, Lb) / per - round(max(La, Lb) / per)) > 0.05:
        per = max(La, Lb)                       # pas de période commune simple : on garde la plus longue

    def fold(R, L0, y0, a):
        out = []
        for r in R:
            u, v = (r[0] / a) % per, (r[1] - y0) / a
            if not any(f == r[2] and min(abs(u - w), per - abs(u - w)) < 0.2 and abs(v - z) < 0.2 for w, z, f in out):
                out.append((u, v, r[2]))
        return out
    U, V = fold(P, lx, yj, alat), fold(Q, lo, yo, ao)
    tol = R_MATCH / 3.8
    best = 0
    for sgn in (1, -1):
        for i in range(len(U)):
            for k in range(len(V)):
                d = U[i][0] - sgn * V[k][0]
                Vs = [((sgn * v[0] + d) % per, v[1], v[2]) for v in V]
                du = np.array([[(x[0] - y[0] + per / 2) % per - per / 2 for y in Vs] for x in U])
                dv = np.array([[x[1] - y[1] for y in Vs] for x in U])
                C = np.where(np.array([[x[2] == y[2] for y in Vs] for x in U]), np.hypot(du, dv), 1e6)
                r_, c_ = linear_sum_assignment(np.where(C <= tol, C, 1e6))
                best = max(best, int(sum(C[a_, b_] <= tol for a_, b_ in zip(r_, c_))))
    return 2 * best / (len(U) + len(V))


def chance_on_peaks(peaks, lx):
    """Probabilité qu'une position prise au hasard le long du joint tombe à moins de E_MATCH d'un pic."""
    if not peaks or not np.isfinite(lx):
        return np.nan
    g = np.arange(0, lx, 0.05)
    pk = np.array(peaks)
    return float(np.mean([np.min(np.abs((x - pk + lx / 2) % lx - lx / 2)) <= E_MATCH for x in g]))


def energy_rank(xs, xs_e, prof, lx):
    """Rang moyen de l'excès d'énergie aux positions xs : part du profil plus basse que la valeur au défaut.
    Au hasard : 0,5 ; défauts sur les maxima : proche de 1. Ne dépend d'aucun seuil."""
    if not xs or prof is None:
        return np.nan
    srt = np.sort(prof)
    vals = np.interp(np.mod(xs, lx), xs_e, prof, period=lx)
    return float(np.mean(np.searchsorted(srt, vals) / len(srt)))


def on_peaks(xs, peaks, lx):
    """Part des positions x à moins de E_MATCH d'un pic (périodique)."""
    if not xs or not peaks:
        return np.nan
    pk = np.array(peaks)
    return float(np.mean([np.min(np.abs((x - pk + lx / 2) % lx - lx / 2)) <= E_MATCH for x in xs]))


def fam_coherence(P, alat):
    ok = [abs(np.linalg.norm(p[3]) / alat - FAM_NORM[p[2]]) <= 0.07 for p in P if p[2] in FAM_NORM]
    return float(np.mean(ok)) if ok else np.nan


def content_verdict(serie, theta, c):
    if serie == "stgb001":
        f = {"cristal": 2 * np.sin(np.radians(theta) / 2), "cristal 90°": 2 * np.sin(np.radians(abs(90 - theta)) / 2)}
    else:
        th_c = min(theta, 180 - theta) if serie == "stgb110" else min(theta, 120 - theta)
        t3 = ev.nearest_csl(serie, theta, (3,))[0]
        tn, sn = ev.nearest_csl(serie, theta, (9, 11) if serie == "stgb110" else (7,))
        f = {"cristal": 2 * np.sin(np.radians(th_c) / 2), "Σ3": 2 * np.sin(np.radians(abs(theta - t3)) / 2),
             f"Σ{sn}": 2 * np.sin(np.radians(abs(theta - tn)) / 2)}
    err = {k: abs(c - v) / max(v, 0.05) for k, v in f.items()}
    k = min(err, key=err.get)
    return k if err[k] <= 0.25 else "aucune"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=os.path.join(ev.OUT, "complet"))
    ap.add_argument("--sans-figures", action="store_true")
    a = ap.parse_args()
    out = os.path.join(a.eval, "grands_angles")
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    dets = [d for d in load(os.path.join(a.eval, "detections.csv")) if d["methode"] == "reseau"]
    pj = load(os.path.join(a.eval, "par_joint.csv"))
    levels = sorted({float(d["niveau"]) for d in dets if d["bruit"] != "aucun"})
    if not levels:
        raise SystemExit("pas de détections bruitées : relancer evaluation.py SANS --sans-bruit")

    by = {}
    for d in dets:
        by.setdefault((d["metal"], d["serie"], int(d["numero"])), []).append(d)
    meta = {}
    for r in pj:
        if r["methode"] == "reseau" and r["bruit"] == "aucun":
            meta[(r["metal"], r["serie"], int(r["numero"]))] = r

    groups = {}
    for r in je.read_labels():
        groups.setdefault((r["metal"], r["serie"], int(r["numero"])), []).append(r)
    rows, prof_cache = [], {}
    for key in sorted(meta, key=lambda k: (k[1], float(meta[k]["angle"] or 0), k[0])):
        m, s, n = key
        r0 = meta[key]
        dd = by.get(key, [])
        clean = [d for d in dd if d["bruit"] == "aucun"]
        lx = float(clean[0]["lx_A"]) if clean else float(dd[0]["lx_A"]) if dd else np.nan
        nyef = os.path.join(je.NYE, f"{m}_{s}_{n}.npz")
        if np.isnan(lx) and os.path.exists(nyef):          # aucune détection : longueur lue dans la carte de Nye
            lx = float(np.load(nyef)["lx"])
        alat = float(dd[0]["alat"]) if dd and dd[0].get("alat") else (3.615 if m == "Cu" else 4.05)
        P = pts(clean)
        S = {}
        for lv in (0.1, 0.2):
            fr = []
            for kind in ("blanc", "correle", "rayures"):
                Q = pts([d for d in dd if d["bruit"] == kind and abs(float(d["niveau"]) - lv) < 1e-6])
                fr.append(matched(P, Q, lx) / len(P) if P else np.nan)
            S[lv] = float(np.nanmean(fr)) if P else np.nan
        # Cu/Al
        other = ("Al" if m == "Cu" else "Cu", s, n)
        cual = np.nan
        if other in by and P:
            o = [d for d in by[other] if d["bruit"] == "aucun"]
            lo, ao = float(o[0]["lx_A"]) if o else lx, (4.05 if other[0] == "Al" else 3.615)
            yj, yo = float(clean[0]["y_joint_A"]), (float(o[0]["y_joint_A"]) if o else 0.0)
            cual = cu_al_agreement(P, lx, yj, alat, pts(o), lo, yo, ao)

        per = periodicity(P, lx) if P else 0
        famc = fam_coherence(P, alat)
        cont = float(np.linalg.norm(np.sum([p[3] for p in P], axis=0))) / lx if P else 0.0
        verdict = content_verdict(s, float(r0["angle"]), cont) if P else "-"
        # calibration : la référence dit-elle « juste » ?
        ref = r0["reference"]
        juste = ""
        if ref == "dxa" and r0["n_dxa"] not in ("0", ""):
            p_, rc_ = float(r0["precision"] or 0), float(r0["rappel"] or 0)
            juste = "oui" if (p_ + rc_ and 2 * p_ * rc_ / (p_ + rc_) >= 0.9) else "non"
        elif s == "stgb001":
            e, efam = ev.expected_001(float(r0["angle"]), lx, alat)
            juste = "oui" if (abs(len(P) - e) < 0.5 and P and np.mean([p[2] == efam for p in P]) >= 0.8) else "non"
        # énergie atomique (signal indépendant du Nye) : défauts prédits et lignes DXA sur les pics ?
        energy_profile.core = None
        xs_e, prof, peaks = energy_profile(f"{m}_{s}_{n}", lx)
        core = energy_profile.core
        prof_cache[key] = (xs_e, prof, peaks)
        yj = float(clean[0]["y_joint_A"]) if clean else (float(np.load(nyef)["y_gb"]) if os.path.exists(nyef) else np.nan)
        xr = [p[0] for p in P if abs(p[1] - yj) < E_HALF]
        e_res = on_peaks(xr, peaks, lx)
        rk_res = energy_rank(xr, xs_e, prof, lx)
        rk_res_c = energy_rank(xr, xs_e, core, lx)
        hasard = chance_on_peaks(peaks, lx)
        cover = on_peaks(peaks, xr, lx) if xr else np.nan
        e_dxa = rk_dxa = rk_dxa_c = np.nan
        if key in groups and os.path.exists(os.path.join(je.NYE, f"{m}_{s}_{n}.npz")):
            jj = je.Joint(m, s, n, groups[key])
            xd = [l["x"] for l in jj.labels if l["ok"] and abs(l["y"] - jj.y_gb) < E_HALF]
            e_dxa = on_peaks(xd, peaks, jj.lx)
            rk_dxa = energy_rank(xd, xs_e, prof, jj.lx)
            rk_dxa_c = energy_rank(xd, xs_e, core, jj.lx)
        fiable = (S[0.2] >= THR["S20"]) and (np.isnan(cual) or cual >= THR["cual"]) and (np.isnan(famc) or famc >= THR["fam"])
        rows.append(dict(metal=m, serie=s, numero=n, angle=r0["angle"], role=r0["role"],
                         reference=ref if (ref != "dxa" or juste) else "aucune", juste=juste, n_det=len(P),
                         S10=round(S[0.1], 3), S20=round(S[0.2], 3), cu_al=round(cual, 3) if not np.isnan(cual) else "",
                         repetitions=per, par_repetition=round(len(P) / per, 2) if per else "",
                         familles_coherentes=round(famc, 3) if not np.isnan(famc) else "",
                         contenu=round(cont, 3), description=verdict, signature_fiable="oui" if fiable and P else "non",
                         famille_majoritaire=max({p[2] for p in P}, key=[p[2] for p in P].count) if P else "",
                         pics_energie=len(peaks), reseau_sur_pic=round(e_res, 3) if not np.isnan(e_res) else "",
                         pics_couverts=round(cover, 3) if not np.isnan(cover) else "",
                         dxa_sur_pic=round(e_dxa, 3) if not np.isnan(e_dxa) else "",
                         hasard_sur_pic=round(hasard, 3) if not np.isnan(hasard) else "",
                         rang_energie_reseau=round(rk_res, 3) if not np.isnan(rk_res) else "",
                         rang_energie_dxa=round(rk_dxa, 3) if not np.isnan(rk_dxa) else "",
                         rang_energie_reseau_coeur=round(rk_res_c, 3) if not np.isnan(rk_res_c) else "",
                         rang_energie_dxa_coeur=round(rk_dxa_c, 3) if not np.isnan(rk_dxa_c) else ""))
        if not a.sans_figures and P:
            figure(m, s, n, dd, rows[-1], os.path.join(out, "figures", f"{m}_{s}_{n}.png"), prof_cache[key])

    with open(os.path.join(out, "synthese.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    dx = [float(r["dxa_sur_pic"]) for r in rows if r["dxa_sur_pic"] != ""]
    print("CRITÈRE ÉNERGÉTIQUE : les lignes DXA tombent-elles sur les pics d'excès d'énergie le long du joint ?")
    if dx:
        for s_ in ("stgb001", "stgb110", "stgb111"):
            rr_ = [r for r in rows if r["dxa_sur_pic"] != "" and r["serie"] == s_ and r["hasard_sur_pic"] != ""]
            if rr_:
                v = [float(r["dxa_sur_pic"]) for r in rr_]
                h = [float(r["hasard_sur_pic"]) for r in rr_]
                sel = [r for r in rr_ if float(r["hasard_sur_pic"]) <= 0.6]
                vs = [float(r["dxa_sur_pic"]) for r in sel]
                hs = [float(r["hasard_sur_pic"]) for r in sel]
                print(f"  {s_} : {len(v)} joints avec DXA ; lignes DXA sur un pic : moyenne {np.mean(v):.2f} "
                      f"(hasard {np.mean(h):.2f}) ; joints où le hasard <= 0,6 : {len(vs)}, DXA {np.mean(vs) if vs else np.nan:.2f} "
                      f"(hasard {np.mean(hs) if hs else np.nan:.2f})")
    print("  Rang de l'énergie aux lignes DXA (hasard = 0,50 ; maxima = 1) :")
    for s_ in ("stgb001", "stgb110", "stgb111"):
        v = [float(r["rang_energie_dxa"]) for r in rows if r["rang_energie_dxa"] != "" and r["serie"] == s_]
        vc = [float(r["rang_energie_dxa_coeur"]) for r in rows if r["rang_energie_dxa_coeur"] != "" and r["serie"] == s_]
        if v:
            print(f"    {s_} : {len(v)} joints, rang moyen {np.mean(v):.2f} (médiane {np.median(v):.2f}, min {np.min(v):.2f}) ; "
                  f"à l'échelle du cœur ({E_CORE} Å) : {np.mean(vc):.2f} (min {np.min(vc):.2f})")
    print("  -> critère valable pour les joints sans DXA seulement si le rang aux lignes DXA est nettement au-dessus de 0,5.\n")
    print("CALIBRATION (joints avec référence) : les indicateurs séparent-ils « juste » et « faux » ?")
    for j in ("oui", "non"):
        rr = [r for r in rows if r["juste"] == j and r["n_det"]]
        if rr:
            med = lambda k: np.nanmedian([float(r[k]) if r[k] != "" else np.nan for r in rr])
            nf = sum(r["signature_fiable"] == "oui" for r in rr)
            print(f"  juste={j:3s} n={len(rr):3d}  S20 méd={med('S20'):.2f}  Cu/Al méd={med('cu_al'):.2f}  "
                  f"familles méd={med('familles_coherentes'):.2f}  réseau sur pic méd={med('reseau_sur_pic'):.2f} "
                  f"(hasard {med('hasard_sur_pic'):.2f})  rang E méd={med('rang_energie_reseau'):.2f} "
                  f"(cœur {med('rang_energie_reseau_coeur'):.2f})  "
                  f"-> classés « fiables » : {nf}/{len(rr)}")
    print("\nSANS RÉFÉRENCE (description, pas de score) :")
    print(f"  {'joint':18s} {'angle':>7s} {'n':>3s} {'S10':>5s} {'S20':>5s} {'Cu/Al':>5s} {'k':>2s} {'/k':>5s} "
          f"{'fam.':>5s} {'contenu':>7s} {'description':>11s} {'famille maj.':>22s} {'pics E':>6s} {'sur pic':>7s} "
          f"{'hasard':>6s} {'rang E':>6s} {'cœur':>5s} {'couverts':>8s}  fiable")
    for r in rows:
        if r["reference"] in ("aucune",) and r["role"] == "test":
            print(f"  {r['metal'] + '_' + r['serie'] + '_' + str(r['numero']):18s} {float(r['angle']):7.2f} {r['n_det']:3d} "
                  f"{r['S10']:5.2f} {r['S20']:5.2f} {str(r['cu_al']):>5s} {r['repetitions']:2d} {str(r['par_repetition']):>5s} "
                  f"{str(r['familles_coherentes']):>5s} {r['contenu']:7.3f} {r['description']:>11s} {r['famille_majoritaire']:>22s} "
                  f"{r['pics_energie']:6d} {str(r['reseau_sur_pic']):>7s} {str(r['hasard_sur_pic']):>6s} "
                  f"{str(r['rang_energie_reseau']):>6s} {str(r['rang_energie_reseau_coeur']):>5s} "
                  f"{str(r['pics_couverts']):>8s}  {r['signature_fiable']}")
    print(f"\nRésultats dans {out}")


def figure(m, s, n, dd, row, path, eprof=(None, None, [])):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    j = je.Joint(m, s, n, [])
    N = ev.norm_i3(j.M)
    sel = np.abs(j.y - j.y_gb) < ev.BAND_EVAL
    ext = (j.x[0], j.x[0] + j.lx, j.y[sel][0], j.y[sel][-1])
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(min(16, max(6, 0.12 * j.lx + 2)), 5.4), sharex=True,
                                  gridspec_kw=dict(height_ratios=[3, 1.2]))
    ax.imshow(N[:, sel].T, origin="lower", cmap="gray_r", extent=ext, aspect="auto")   # même largeur que le profil
    fi = {f: k for k, f in enumerate(je.FAMILIES)}
    for d in dd:
        if d["famille"] not in fi:
            continue
        k = fi[d["famille"]]
        x, y = float(d["x_A"]), float(d["y_A"])
        if d["bruit"] == "aucun":
            ax.plot(x, y, ev.MARKERS[k], color=ev.COLORS[k], ms=7)
            ax.annotate("", xy=(x + 1.5 * float(d["bx_A"]), y + 1.5 * float(d["by_A"])), xytext=(x, y),
                        arrowprops=dict(arrowstyle="->", color=ev.COLORS[k], lw=1))
        elif abs(float(d["niveau"]) - 0.2) < 1e-6:
            ax.plot(x, y, ev.MARKERS[k], mfc="none", mec=ev.COLORS[k], ms=12, mew=0.8, alpha=0.7)
    h = [Line2D([], [], ls="", marker="o", color="0.3", ms=7, label="sans bruit (flèche = b x1,5)"),
         Line2D([], [], ls="", marker="o", mfc="none", mec="0.3", ms=11, label="bruit 20 % (3 types)")]
    h += [Line2D([], [], ls="", marker=ev.MARKERS[k], color=ev.COLORS[k], label=f) for f, k in fi.items()]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7, frameon=False)
    ax.set_ylabel("y (Å)")
    xs_e, prof, peaks = eprof
    if prof is not None:
        ax2.plot(xs_e + j.x[0], prof, color="#c0392b", lw=1.2)
        for pk in peaks:
            ax2.axvline(pk + j.x[0], color="#c0392b", lw=0.6, ls=":")
            ax.axvline(pk + j.x[0], color="#c0392b", lw=0.5, ls=":", alpha=0.6)
        ax2.set_ylabel("ΔE (eV/Å)", fontsize=8)
    else:
        ax2.text(0.5, 0.5, "pas d'énergie atomique", transform=ax2.transAxes, ha="center", fontsize=8)
    ax2.set_xlabel("x (Å)")
    ax2.set_title("excès d'énergie le long du joint (atomes à moins de 6 Å) ; pointillés : pics", fontsize=7.5)
    ax.set_title(f"{m} [{s[4:]}] {float(row['angle']):.2f}°  |  S20={row['S20']:.2f}  Cu/Al={row['cu_al']}  "
                 f"k={row['repetitions']}  contenu={row['contenu']:.3f} ({row['description']})  fiable : {row['signature_fiable']}",
                 fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
