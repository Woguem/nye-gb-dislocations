"""
Révision article 1 -- Vues atomiques (CNA) des joints de la Fig. 3, alignées sur leurs cartes de Nye.

Pour chaque joint : structure relaxée de la base de Tschopp (GB_data, lecture seule), analyse des voisins communs
(CNA adaptative d'OVITO : CFC vert, HC rouge, CC bleu, autres gris), projetée selon l'axe de flexion z, dans la même
fenêtre que la carte de Nye de la Fig. 3 (x de 0 à l_x de la carte, y à ±11 Å du joint). Par-dessus : les étiquettes
DXA (cercles de 2,5 Å, magenta si incertaines) et les détections du réseau (famille = forme + couleur), comme Fig. 3.
Sous chaque vue atomique : la carte de Nye du même joint (fonction draw_joint de figures_article.py).

Sorties (dans redaction/figures_npj/figures_npj/) :
  fig2_atomique.pdf/.png        les joints demandés, vue atomique au-dessus de la carte (jet) ;
  atomique/<joint>.pdf/.png     une vue atomique seule par joint.
Rien n'est écrit dans GB_data/.

Usage (depuis revision_article1/) :
  python3 -u vues_atomiques.py                                  les six joints de la Fig. 3
  python3 -u vues_atomiques.py --exemples Cu_stgb001_5 Cu_stgb110_20   deux joints seulement (version courte)
"""
import argparse
import glob
import os
import warnings

import numpy as np

import figures_article as fa
import jeu_entrainement as je

warnings.filterwarnings("ignore", message=".*OVITO.*PyPI")

BASE = os.path.dirname(je.REV)
GB_DATA = os.path.join(BASE, "GB_data")                       # lecture seule
CNA_COL = {0: "#b5b5b5", 1: "#3cb44b", 2: "#e6194b", 3: "#4363d8", 4: "#f58231"}
CNA_EN = {0: "other", 1: "FCC", 2: "HCP (stacking fault)", 3: "BCC", 4: "icosahedral"}
Y_WIN = 11.0                                                   # Å, comme la Fig. 3


def structure_path(metal, serie, num):
    d = os.path.join(GB_DATA, f"lammps15May2015_{metal}", f"lammps15May2015_{metal}")
    p = os.path.join(d, f"lammps15May15.{metal}.{serie}_{num}.dat")
    if not os.path.exists(p):
        cand = glob.glob(os.path.join(GB_DATA, "**", f"lammps15May15.{metal}.{serie}_{num}.dat"), recursive=True)
        if not cand:
            raise FileNotFoundError(p)
        p = cand[0]
    return p


def cna(path):
    """Positions (x mesuré depuis l'origine de la boîte, comme les cartes de Nye et les étiquettes), type CNA, lx0."""
    from ovito.io import import_file
    from ovito.modifiers import CommonNeighborAnalysisModifier

    pipe = import_file(path)

    def set_pbc(frame, data):
        data.cell_.pbc = (True, False, True)

    pipe.modifiers.append(set_pbc)
    pipe.modifiers.append(CommonNeighborAnalysisModifier())
    data = pipe.compute()
    cell = np.asarray(data.cell)
    origin = cell[:, 3]
    lx0 = float(np.linalg.norm(cell[:, 0]))
    pos = np.asarray(data.particles.positions) - origin
    st = np.asarray(data.particles["Structure Type"]).astype(int)
    return pos, st, lx0, float(origin[1])


def draw_atoms(plt, ax, key, joint, labels_rows, dets, angles, tag="", xmax=None):
    m, s, num = key
    pos, st, lx0, oy = cna(structure_path(m, s, num))
    lx = joint.lx
    xmax = xmax or lx                                           # largeur affichée (répétition périodique si xmax > lx)
    nper = int(np.ceil(xmax / lx))
    y_rel = pos[:, 1] + oy - joint.y_gb                         # y absolu des cartes = y depuis l'origine + origine
    sel = np.abs(y_rel) < Y_WIN + 1.0
    x0 = np.mod(pos[sel, 0], lx0)
    yy = y_rel[sel]
    tt = st[sel]
    nrep = int(np.ceil(xmax / lx0)) + 1
    X = np.concatenate([x0 + k * lx0 for k in range(nrep)])
    Yv = np.tile(yy, nrep)
    T = np.tile(tt, nrep)
    keep = X <= xmax + 0.5
    X, Yv, T = X[keep], Yv[keep], T[keep]
    for t in (1, 3, 4, 2, 0):                                 # défauts dessinés en dernier, par-dessus le CFC
        q = T == t
        if q.any():
            ax.scatter(X[q], Yv[q], s=2.2, c=CNA_COL[t], lw=0, zorder=2 if t == 1 else 3)
    # étiquettes DXA et détections : mêmes conventions que la Fig. 3 (fond clair)
    for k in range(1, nper):
        ax.axvline(k * lx, color="0.4", lw=0.6, ls=(0, (2, 2)), zorder=1)
    for l, xx in [(l, l["x"] + k * lx) for l in joint.labels for k in range(nper)]:
        if abs(l["y"] - joint.y_gb) > 12:
            continue
        ax.add_patch(plt.Circle((xx, l["y"] - joint.y_gb), 2.5, fill=False, lw=1.1, zorder=4,
                                ec="black" if l["ok"] else fa.C_UNCERTAIN))
    for d in dets:
        if d["methode"] != "reseau" or d["bruit"] != "aucun" or (d["metal"], d["serie"], d["numero"]) != key:
            continue
        f = je.FAMILIES.index(d["famille"]) if d["famille"] in je.FAMILIES else None
        for k in range(nper):
            ax.plot(float(d["x_A"]) + k * lx, float(d["y_A"]) - float(d["y_joint_A"]), fa.FAM_MK[f] if f is not None else "o",
                    ms=4.6, color=fa.FAM_COL[f] if f is not None else "0.3", mec="white", mew=0.6, zorder=6)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-Y_WIN, Y_WIN)
    ax.set_aspect("equal")
    ax.set_facecolor("white")
    ax.grid(False)
    ax.set_xticklabels([])
    ax.set_ylabel("y (Å)")
    ax.set_title(f"{m} {fa.SER[s]}  θ = {fa.fnum(angles.get(key)):.2f}°  — atomic structure (CNA)", fontsize=7.5, loc="left")
    if tag:
        ax.annotate(tag, xy=(0, 1), xycoords="axes fraction", xytext=(-30, 6), textcoords="offset points",
                    fontsize=10, fontweight="bold", va="bottom")
    print(f"  {m}_{s}_{num} : {sel.sum()} atomes dans la fenêtre ; CFC {np.mean(tt == 1):.2f}, HC {np.mean(tt == 2):.2f}, "
          f"autres {np.mean(tt == 0):.2f}", flush=True)


def cna_legend(plt):
    from matplotlib.lines import Line2D
    return [Line2D([], [], marker="o", ls="", color=CNA_COL[t], ms=5, label=CNA_EN[t]) for t in (1, 2, 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exemples", nargs="+", default=fa.DEFAULT_EXAMPLES)
    a = ap.parse_args()
    plt = fa.setup()
    fa.CARTE = "jet"
    dets, labels, roles, angles = fa.joint_inputs()
    keys = [tuple(n.split("_")) for n in a.exemples]
    n = len(keys)
    ncol = 2 if n > 1 else 1
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(2 * nrow, ncol, figsize=(fa.W_FULL, 2.6 * nrow + 1.0), squeeze=False)
    # même largeur affichée pour tous les panneaux : la plus grande période, au moins 40 Å ; les joints plus courts
    # sont répétés périodiquement (tirets verticaux = limites de période)
    lxs = [je.Joint(k_[0], k_[1], int(k_[2]), [x for x in labels if (x["metal"], x["serie"], x["numero"]) == k_]).lx for k_ in keys]
    XW = max(40.0, max(lxs))
    print(f"  largeur affichée commune : {XW:.1f} Å (périodes : " + ", ".join(f"{v:.1f}" for v in lxs) + ")")
    os.makedirs(os.path.join(fa.OUT, "atomique"), exist_ok=True)
    im = None
    for k, key in enumerate(keys):
        r, c = 2 * (k // ncol), k % ncol
        rows = [x for x in labels if (x["metal"], x["serie"], x["numero"]) == key]
        joint = je.Joint(key[0], key[1], int(key[2]), rows)
        draw_atoms(plt, axs[r][c], key, joint, rows, dets, angles, tag="abcdefgh"[k], xmax=XW)
        im = fa.draw_joint(plt, axs[r + 1][c], key, dets, labels, angles, xmax=XW)
        axs[r + 1][c].set_title("")
        # vue atomique seule
        f1, a1 = plt.subplots(figsize=(fa.W_FULL / 2, 1.6))
        draw_atoms(plt, a1, key, joint, rows, dets, angles)
        a1.set_xticklabels([str(int(t)) for t in a1.get_xticks()])
        a1.set_xlabel("x along the boundary (Å)")
        a1.legend(handles=cna_legend(plt), loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=3, fontsize=6)
        f1.savefig(os.path.join(fa.OUT, "atomique", "_".join(key) + ".pdf"), bbox_inches="tight")
        f1.savefig(os.path.join(fa.OUT, "atomique", "_".join(key) + ".png"), dpi=300, bbox_inches="tight")
        plt.close(f1)
    for k in range(n, nrow * ncol):
        axs[2 * (k // ncol)][k % ncol].axis("off")
        axs[2 * (k // ncol) + 1][k % ncol].axis("off")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    if im is not None:
        fa.add_colorbar(fig, im, [0.3, 0.115, 0.4, 0.012])               # barre de couleur au-dessus de la légende
    fig.legend(handles=cna_legend(plt) + fa.legend_handles(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.075), fontsize=6.3)
    fa.save(fig, "fig2_atomique" if n == 6 else "fig2_atomique_" + str(n))
    plt.close(fig)


if __name__ == "__main__":
    main()
