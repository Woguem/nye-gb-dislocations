"""
Révision article 1 -- Figures de l'article (npj Computational Materials), en anglais, à partir des résultats DÉJÀ produits.
Aucun calcul n'est relancé : le script lit les .csv / .npz des étapes précédentes et trace.

Figures (PDF vectoriel + PNG 300 dpi, largeur pleine page 180 mm) dans revision_article1/redaction/figures_npj/figures_npj/ :
  fig2_exemples        joints de TEST : ||alpha_i3||, lignes DXA, détections du réseau (famille, b dans le plan)
  fig3_comparaison     F1 par axe, courbes précision-rappel, familles justes, |Δb| : réseau contre méthodes simples
  fig4_robustesse      F1 selon le bruit (blanc, corrélé, rayures) et selon la résolution ; toutes séries, [110], [111]
  fig5_physique        Frank-Bilby (espacement, parité, |b| prédit, erreur relative), Read-Shockley, E_d/K
  fig6_grands_angles   indicateurs de fiabilité (joints avec / sans référence) et profil d'énergie d'un exemple
  avec --supp : supp_joints/<joint>.png (une carte par joint) et figS_tuiles (tuiles d'entraînement augmentées)
  avec --experimental : fig9_experimental, joint Al [111] Sigma13b vu en HAADF-STEM : colonnes atomiques
      (nye_image/<joint>/colonnes.csv, écrit par nye_image.py) et carte de Nye calculée sur l'image, avec les
      dislocations de la carte, les détections du réseau alpha_i3 seul (modeles/unet_c3_g0.pt) et celles de B1.
      La carte et les détections sont recalculées par nye_image.analyse : rien n'est lu dans les sorties imprimées.
Tableaux : figures_npj/frank_bilby.csv (une ligne par joint [001], et [111] jusqu'à 30°) et figures_npj/tableau1_donnees.csv.

Usage (depuis revision_article1/) :
  python3 -u figures_article.py                     toutes les figures
  python3 -u figures_article.py --seulement 5       une seule figure (2 à 6)
  python3 -u figures_article.py --exemples Cu_stgb001_10 Al_stgb110_20 ...   joints de la Fig. 2 (joints de TEST)
  python3 -u figures_article.py --exemple-energie Cu_stgb111_3               joint du panneau (c) de la Fig. 6
  python3 -u figures_article.py --supp             en plus : une carte en anglais par joint (supp_joints/) et figS_tuiles
  python3 -u figures_article.py --seulement 2 --supp --annexes --carte jet   + tableaux LaTeX des informations supplémentaires (annexes/)
  python3 -u figures_article.py --experimental     seulement la figure des images expérimentales (fig9_experimental)
  Fig. 3 du manuscrit : toujours deux versions, fig2_exemples_jet et fig2_exemples_gris ; --carte ne règle que les cartes supplémentaires
Chaque figure est indépendante : si une entrée manque, la figure est sautée avec un message, les autres sont faites.
"""
import argparse
import csv
import os
import traceback

import numpy as np

import jeu_entrainement as je

REV = je.REV
OUT = os.path.join(REV, "redaction", "figures_npj", "figures_npj")   # dossier des figures de l'article
EVAL = os.path.join(REV, "evaluation", "complet")
W_FULL = 7.08                     # pouces (180 mm)

C_NET, C_SIMPLE, C_C3, C_V2 = "#257de0", "#f47230", "#00b894", "#8a94a3"
MAP_CMAP = {"gris": "Greys", "magma": "magma_r", "jet": "jet"}
CARTE = "jet"                     # palette des cartes des informations supplémentaires ; option --carte
C_UNCERTAIN = "#ff00ff"            # magenta : absent de jet et du gris, réservé aux étiquettes DXA incertaines
C_METAL = {"Cu": "#f47230", "Al": "#257de0"}
FAM_COL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
FAM_EN = ["stair-rod ⅙⟨110⟩", "Hirth ⅓⟨100⟩", "Shockley ⅙⟨112⟩", "Shockley pair ⅓⟨110⟩", "Frank ⅓⟨111⟩",
          "perfect ½⟨110⟩", "a⟨100⟩"]
SER = {"": "all axes", "stgb001": "[001]", "stgb110": "[110]", "stgb111": "[111]"}
NOISE_EN = {"blanc": "white noise", "correle": "correlated noise", "rayures": "stripes (unseen)"}
DEFAULT_EXAMPLES = ["Cu_stgb001_5", "Al_stgb001_24", "Cu_stgb110_20", "Al_stgb110_20", "Cu_stgb111_3", "Al_stgb111_2"]


# ============================================================
# Outils
# ============================================================
def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.4, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5})
    return plt


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    print(f"  -> figures_npj/{name}.pdf et .png", flush=True)


def letter(ax, s, dx=-0.12, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def read(path):
    if not os.path.exists(path):
        raise FileNotFoundError(os.path.relpath(path, REV))
    with open(path) as fh:
        return list(csv.DictReader(fh))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def net_table(path):
    """{(série, bruit, niveau): ligne} des lignes « reseau » du test, depuis un resume.csv d'evaluation.py."""
    if not os.path.exists(path):
        return None
    return {(r.get("serie", ""), r["bruit"], round(float(r["niveau"]), 2)): r
            for r in read(path) if r.get("role") == "test" and r["methode"] == "reseau"}


def simple_unique():
    """F1 : meilleure de B1/B2 en réglage unique ; famille et |Δb| : B1 + intégrale (réglage unique)."""
    f1, fam = {}, {}
    for r in read(os.path.join(REV, "reglage_unique", "comparaison.csv")):
        k = (r.get("serie", ""), r["bruit"], round(float(r["niveau"]), 2))
        if r["methode"] in ("B1_unique", "B2_unique"):
            f1[k] = max(f1.get(k, 0.0), fnum(r["f1"]))
        if r["methode"] == "B1+integrale_unique":
            fam[k] = r
    return f1, fam


def levels(kind):
    return [("aucun", 0.0)] + [(kind, lv) for lv in (0.1, 0.2, 0.3, 0.5)]


def theory_001(theta, alat):
    """Espacement de Frank-Bilby [001] : a<100> et theta jusqu'à 45°, a/2<110> et 90° - theta au-delà."""
    if theta <= 45.0:
        return alat / (2 * np.sin(np.radians(theta) / 2)), 1.0
    return (alat / np.sqrt(2)) / (2 * np.sin(np.radians(90.0 - theta) / 2)), 1 / np.sqrt(2)


THETA_MAX_111 = 30.0   # au-delà, le joint [111] est plus proche de la macle Σ3 (60°) que du cristal : pas de référence simple


def theory_111(theta, alat):
    """Espacement de Frank-Bilby [111] : ½<110> (|b| = a/√2) et θ jusqu'à 30° ; None au-delà (référence = macle, exclue)."""
    if theta > THETA_MAX_111:
        return None
    return (alat / np.sqrt(2)) / (2 * np.sin(np.radians(theta) / 2)), 1 / np.sqrt(2)


THEORY = {"stgb001": theory_001, "stgb111": theory_111}


# ============================================================
# Fig. 2 : exemples
# ============================================================
FAM_MK = ["o", "s", "^", "D", "v", "P", "X"]      # une forme par famille (lisible aussi sans la couleur)
JET_BG = "#00007f"                                 # bleu du fond de jet / magma (légende)


def colored_map():
    return CARTE != "gris"


def draw_joint(plt, ax, key, dets, labels, angles, tag="", xmax=None):
    """Une carte : ||alpha_i3|| normalisée, lignes DXA (cercles de 2,5 Å), détections du réseau (famille = forme + couleur,
    b dans le plan x1,5). Sur un fond coloré (jet, magma), symboles cerclés de blanc et flèches blanches cerclées de noir."""
    import matplotlib.patheffects as pe
    m, s, num = key
    rows = [r for r in labels if (r["metal"], r["serie"], r["numero"]) == key]
    j = je.Joint(m, s, int(num), rows)
    N = np.sqrt((j.M[[2, 5, 8]] ** 2).sum(axis=0))
    N = N / max(np.percentile(N, 99.7), 1e-12)
    Y = j.y - j.y_gb
    # xmax : largeur affichée commune à plusieurs panneaux ; la carte (périodique en x) est alors répétée
    nrep = int(np.ceil(xmax / j.lx)) if xmax else 1
    im = ax.imshow(np.tile(N, (nrep, 1)).T, origin="lower", cmap=MAP_CMAP[CARTE], aspect="equal", interpolation="bilinear",
                   extent=[0, nrep * j.lx, Y[0] - j.dy / 2, Y[-1] + j.dy / 2], vmin=0, vmax=1)
    col = colored_map()
    for k in range(1, nrep):
        ax.axvline(k * j.lx, color="white" if col else "0.4", lw=0.6, ls=(0, (2, 2)), zorder=2)
    reps = lambda x: [x + k * j.lx for k in range(nrep)]
    for l in [dict(l, x=xx) for l in j.labels for xx in reps(l["x"])]:
        if abs(l["y"] - j.y_gb) > 12:
            continue
        ec = (("white" if col else "black") if l["ok"] else C_UNCERTAIN)
        circ = plt.Circle((l["x"], l["y"] - j.y_gb), 2.5, fill=False, lw=1.4 if col else 1.1, zorder=3, ec=ec, ls="-")
        if col or not l["ok"]:
            circ.set_path_effects([pe.withStroke(linewidth=2.6, foreground="black" if (col and l["ok"]) else "white")])
        ax.add_patch(circ)
    dd = [d for d in dets if d["methode"] == "reseau" and d["bruit"] == "aucun"
          and (d["metal"], d["serie"], d["numero"]) == key]
    for d, x in [(d, xx) for d in dd for xx in reps(float(d["x_A"]))]:
        y = float(d["y_A"]) - float(d["y_joint_A"])
        f = je.FAMILIES.index(d["famille"]) if d["famille"] in je.FAMILIES else None
        c = FAM_COL[f] if f is not None else "0.3"
        mk = FAM_MK[f] if f is not None else "o"
        bx, by = float(d["bx_A"]), float(d["by_A"])
        if np.hypot(bx, by) > 0.3:
            a = ax.annotate("", xy=(x + 1.5 * bx, y + 1.5 * by), xytext=(x, y), zorder=5,
                            arrowprops=dict(arrowstyle="-|>", color="white" if col else c, lw=1.1 if col else 0.9,
                                            mutation_scale=7 if col else 6))
            if col:
                a.arrow_patch.set_path_effects([pe.withStroke(linewidth=2.6, foreground="black")])
        ln, = ax.plot(x, y, mk, ms=6.0 if col else 4.6, color=c, mec="black" if col else "white",
                      mew=0.7 if col else 0.6, zorder=6)
        if col:
            ln.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])
    ax.set_xlim(0, xmax if xmax else j.lx)
    ax.set_ylim(-11, 11)
    ax.grid(False)
    n_dxa = sum(1 for l in j.labels if l["ok"] and abs(l["y"] - j.y_gb) < 25)      # même bande que les détections
    ax.set_title(f"{m} {SER[s]}  θ = {fnum(angles.get(key)):.2f}°  ({len(dd)} predicted, {n_dxa} DXA)",
                 fontsize=7.5, loc="left")
    if tag:
        ax.annotate(tag, xy=(0, 1), xycoords="axes fraction", xytext=(-30, 6), textcoords="offset points",
                    fontsize=10, fontweight="bold", va="bottom")
    ax.set_xlabel("x along the boundary (Å)")
    ax.set_ylabel("y (Å)")
    return im


def legend_handles():
    from matplotlib.lines import Line2D
    col = colored_map()
    bg = JET_BG if col else "white"
    import matplotlib.patheffects as pe
    h = [Line2D([], [], marker="o", ls="", color=bg, mec="white" if col else "black", mew=1.8 if col else 1.3, ms=9, label="DXA (reliable)"),
         Line2D([], [], marker="o", ls="", color=bg, mec=C_UNCERTAIN, mew=1.8, ms=9, label="DXA (uncertain, ignored)")]
    if col:
        h[0].set_path_effects([pe.withStroke(linewidth=3.2, foreground="black")])
    h[1].set_path_effects([pe.withStroke(linewidth=3.2, foreground="white")])
    return h + [Line2D([], [], marker=mk, ls="", color=c, mec="black" if col else "white", mew=0.7, ms=6, label=f)
                for c, mk, f in zip(FAM_COL, FAM_MK, FAM_EN)]


def add_colorbar(fig, im, rect):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("‖α$_{i3}$‖ / 99.7th percentile of the map", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)


def joint_inputs():
    dets = read(os.path.join(EVAL, "detections.csv"))
    labels = je.read_labels()
    roles = {(r["metal"], r["serie"], r["numero"]): r["role"] for r in read(os.path.join(os.path.dirname(je.LABELS), "joints.csv"))}
    angles = {(r["metal"], r["serie"], r["numero"]): r["angle"] for r in read(os.path.join(os.path.dirname(je.LABELS), "joints.csv"))}
    return dets, labels, roles, angles


def fig2(plt, names):
    """Fig. 3 du manuscrit, en deux versions : jet (fig2_exemples_jet) et gris (fig2_exemples_gris)."""
    global CARTE
    garde = CARTE
    try:
        for carte in ("jet", "gris"):
            CARTE = carte
            fig2_une(plt, names, f"fig2_exemples_{carte}")
    finally:
        CARTE = garde


def fig2_une(plt, names, nom):
    dets, labels, roles, angles = joint_inputs()
    n = len(names)
    ncol = 2
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(W_FULL, 1.55 * nrow + 0.6), squeeze=False)
    for k, name in enumerate(names):
        ax = axs[k // ncol][k % ncol]
        key = tuple(name.split("_"))
        if roles.get(key) == "gabarit":
            print(f"  ATTENTION : {name} est un GABARIT (joint d'entraînement) ; choisir un joint de test")
        im = draw_joint(plt, ax, key, dets, labels, angles, tag="abcdefgh"[k])
    for k in range(n, nrow * ncol):
        axs[k // ncol][k % ncol].axis("off")
    fig.legend(handles=legend_handles(), loc="lower left", ncol=3, bbox_to_anchor=(0.0, -0.03), fontsize=6.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    add_colorbar(fig, im, [0.72, 0.035, 0.25, 0.018])
    save(fig, nom)
    plt.close(fig)


def supp_joints(plt):
    """Informations supplémentaires : une carte en anglais pour CHAQUE joint (figures_npj/supp_joints/)."""
    dets, labels, roles, angles = joint_inputs()
    keys = sorted({(r["metal"], r["serie"], r["numero"]) for r in labels}, key=lambda k: (k[1], k[0], int(k[2])))
    d = os.path.join(OUT, "supp_joints")
    os.makedirs(d, exist_ok=True)
    for key in keys:
        if not os.path.exists(os.path.join(je.NYE, "_".join(key) + ".npz")):
            continue
        try:
            fig = plt.figure(figsize=(W_FULL, 2.7))
            ax = fig.add_axes([0.07, 0.36, 0.66, 0.54])          # carte ; légende à droite ; barre de couleur dessous
            im = draw_joint(plt, ax, key, dets, labels, angles)
            role = {"gabarit": "training template", "test": "test", "nye_invalide": "outside validity domain"}.get(roles.get(key, ""), "")
            ax.set_title(ax.get_title(loc="left") + (f"   [{role}]" if role else ""), fontsize=7.5, loc="left")
            fig.legend(handles=legend_handles(), loc="center left", bbox_to_anchor=(0.75, 0.6), fontsize=6.5)
            add_colorbar(fig, im, [0.2, 0.13, 0.4, 0.035])
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(d, "_".join(key) + "." + ext), dpi=200, bbox_inches="tight", pad_inches=0.05)
            plt.close(fig)
        except Exception as e:
            print(f"  {'_'.join(key)} : {e}")
            plt.close("all")
    print(f"  -> figures_npj/supp_joints/ ({len(os.listdir(d))} fichiers, pdf et png)")


def supp_tiles(plt, n=8):
    """Informations supplémentaires : tuiles d'entraînement augmentées (en anglais), même palette que la Fig. 2."""
    import matplotlib.patheffects as pe
    bank = je.TemplateBank("gabarit")
    rng = np.random.default_rng(7)
    col = colored_map()
    fig, axs = plt.subplots(2, n // 2, figsize=(W_FULL, 4.6))
    for ax in axs.ravel():
        T, labs, info = je.sample_tile(bank, rng)
        img = np.sqrt(T[2] ** 2 + T[5] ** 2 + T[8] ** 2).T
        img = img / max(np.percentile(img, 99.7), 1e-12)
        im = ax.imshow(img, origin="lower", cmap=MAP_CMAP[CARTE], vmin=0, vmax=1,
                       extent=(0, je.TILE * je.PIX, 0, je.TILE * je.PIX))
        for l in labs:
            x, y = (l["px"] + 0.5) * je.PIX, (l["py"] + 0.5) * je.PIX
            if not l["ok"]:
                ln, = ax.plot(x, y, "x", color=C_UNCERTAIN, ms=5.5, mew=1.4)
                ln.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])
                continue
            c = FAM_COL[l["fam"]]
            a = ax.annotate("", xy=(x + 2 * l["b"][0], y + 2 * l["b"][1]), xytext=(x, y), zorder=5,
                            arrowprops=dict(arrowstyle="-|>", color="white" if col else c, lw=1.0, mutation_scale=6))
            if col:
                a.arrow_patch.set_path_effects([pe.withStroke(linewidth=2.4, foreground="black")])
            ln, = ax.plot(x, y, FAM_MK[l["fam"]], ms=5.5, color=c, mec="black" if col else "white", mew=0.7, zorder=6)
            if col:
                ln.set_path_effects([pe.withStroke(linewidth=2.4, foreground="white")])
        m, s, num = info["joint"].split("_")
        ax.set_title(f"{m} {SER[s]} #{num}, f = {info['f']:.2f}, r = {info['r']:.1f} Å", fontsize=6.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    h = legend_handles()[2:]
    from matplotlib.lines import Line2D
    h.append(Line2D([], [], ls="", marker="x", color=C_UNCERTAIN, mew=1.4, label="uncertain label (ignored)"))
    fig.legend(handles=h, loc="lower left", ncol=3, fontsize=6.3, bbox_to_anchor=(0.0, 0.0))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.2, wspace=0.06, hspace=0.22)
    add_colorbar(fig, im, [0.72, 0.07, 0.25, 0.02])
    save(fig, "figS_tuiles")
    plt.close(fig)


# ============================================================
# Fig. 3 : comparaison avec les méthodes simples
# ============================================================
def fig3(plt):
    import pr_et_tirages as pt
    ens = net_table(os.path.join(EVAL, "resume.csv"))
    seeds = [t for t in (net_table(os.path.join(REV, "evaluation", f"graine_{g}", "resume.csv")) for g in range(3)) if t]
    sf1, sfam = simple_unique()
    pr = read(os.path.join(REV, "pr_tirages", "pr.csv"))
    fig = plt.figure(figsize=(W_FULL, 4.6))
    gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.35)

    # (a) F1 par axe, cartes propres
    ax = fig.add_subplot(gs[0, 0])
    xs = np.arange(4)
    keys = [(s, "aucun", 0.0) for s in ("", "stgb001", "stgb110", "stgb111")]
    yn = [fnum(ens[k]["f1"]) for k in keys]
    ys = [sf1.get(k, np.nan) for k in keys]
    ax.bar(xs - 0.19, yn, 0.36, color=C_NET, label="network (ensemble)")
    ax.bar(xs + 0.19, ys, 0.36, color=C_SIMPLE, label="best simple method")
    if seeds:
        sv = np.array([[fnum(t[k]["f1"]) for k in keys] for t in seeds])
        ax.errorbar(xs - 0.19, sv.mean(0), yerr=sv.std(0, ddof=1) if len(seeds) > 1 else None, fmt="none",
                    ecolor="black", elinewidth=0.8, capsize=2, label="single seeds (mean ± s.d.)")
    ax.set_xticks(xs, [SER[k[0]] for k in keys])
    ax.set_ylim(0, 1.45)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("F1 (clean maps)")
    ax.legend(loc="upper left", fontsize=5.6)
    ax.grid(axis="x", visible=False)
    letter(ax, "a", dx=-0.25)

    # (b, c) précision-rappel
    for col, (s, lab) in enumerate((("toutes", "all axes"), ("stgb110", "[110]")), start=1):
        ax = fig.add_subplot(gs[0, col])
        meths = (("reseau", C_NET, "network"), ("B1_unique", C_SIMPLE, "B1"), ("B2_unique", "#6a4ce2", "B2"))
        if not any(r["methode"] == "B1_unique" for r in pr):
            print("  ATTENTION : pr_tirages/pr.csv ne contient pas le réglage unique (relancer pr_et_tirages.py) ; "
                  "courbes des méthodes simples réglées sur cartes propres")
            meths = (("reseau", C_NET, "network"), ("B1", C_SIMPLE, "B1, tuned on clean maps"), ("B2", "#6a4ce2", "B2, tuned on clean maps"))
        for m, c, name in meths:
            rr = sorted((float(r["seuil"]), float(r["precision"]), float(r["rappel"])) for r in pr
                        if r["serie"] == s and r["methode"] == m)
            if not rr:
                continue
            P, R = [x[1] for x in rr], [x[2] for x in rr]
            o = np.argsort(R)
            ax.plot(np.array(R)[o], np.array(P)[o], "-", color=c, label=f"{name}: AP {pt.ap_of(P, R):.2f}")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.set_title(f"Precision–recall, {lab}", fontsize=7.5)
        ax.legend(loc="lower left", fontsize=6)
        letter(ax, "bc"[col - 1], dx=-0.25)

    # (d, e) familles et |Δb| sous bruit
    conds = [("aucun", 0.0), ("blanc", 0.2), ("blanc", 0.5), ("correle", 0.2), ("correle", 0.5), ("rayures", 0.2), ("rayures", 0.5)]
    clab = ["clean", "white\n20 %", "white\n50 %", "corr.\n20 %", "corr.\n50 %", "stripes\n20 %", "stripes\n50 %"]
    for col, (key, ylab) in enumerate((("famille", "correct family (fraction)"), ("erreur_b_A", "median |Δb| (Å)"))):
        ax = fig.add_subplot(gs[1, 0:2] if col == 0 else gs[1, 2])
        xs = np.arange(len(conds))
        yn = [fnum(ens[("", k, lv)][key]) for k, lv in conds]
        ys = [fnum(sfam[("", k, lv)][key]) if ("", k, lv) in sfam else np.nan for k, lv in conds]
        if col == 0:
            ax.bar(xs - 0.19, yn, 0.36, color=C_NET, label="network")
            ax.bar(xs + 0.19, ys, 0.36, color=C_SIMPLE, label="B1 + Voronoi integral of α")
            ax.set_ylim(0, 1.25)
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_xticks(xs, clab)
            ax.legend(loc="upper right", fontsize=6, ncol=2)
        else:
            ax.plot(xs, yn, "o-", color=C_NET, ms=3.5, label="network")
            ax.plot(xs, ys, "s-", color=C_SIMPLE, ms=3.5, label="B1 + integral")
            ax.set_yscale("log")
            ax.set_xticks(xs, [c.replace("\n", " ") for c in clab], rotation=60, ha="right", fontsize=6)
            ax.legend(fontsize=6)
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
        letter(ax, "de"[col], dx=-0.1 if col == 0 else -0.25)
    save(fig, "fig3_comparaison")
    plt.close(fig)


# ============================================================
# Fig. 4 : robustesse au bruit et à la résolution
# ============================================================
def fig4(plt, rows=("",), name="fig4_robustesse"):
    """Article : F1 tous axes confondus (une ligne). SI : rows=("", "stgb110", "stgb111")."""
    ens = net_table(os.path.join(EVAL, "resume.csv"))
    c3 = net_table(os.path.join(REV, "evaluation", "c3", "resume.csv"))
    seeds = [t for t in (net_table(os.path.join(REV, "evaluation", f"graine_{g}", "resume.csv")) for g in range(3)) if t]
    sf1, _ = simple_unique()
    res = {}
    for tag in ("ensemble", "c3"):
        p = os.path.join(REV, "resolution", tag, "resultats.csv")
        if os.path.exists(p):
            for r in read(p):
                res[(tag, r.get("serie", ""), r["methode"], float(r["resolution"]), r["bruit"])] = fnum(r["f1"])
    nr_ = len(rows)
    fig, axs = plt.subplots(nr_, 4, figsize=(W_FULL, 1.1 + 1.45 * nr_), sharey=True, squeeze=False)
    for i, s in enumerate(rows):
        for jj, kind in enumerate(("blanc", "correle", "rayures")):
            ax = axs[i][jj]
            L = levels(kind)
            x = [100 * lv for _, lv in L]
            g = lambda t: [fnum(t[(s, k, round(lv, 2))]["f1"]) if t and (s, k, round(lv, 2)) in t else np.nan for k, lv in L]
            ax.plot(x, g(ens), "o-", color=C_NET, ms=3, label="network (ensemble of 3 seeds)")
            if c3:
                ax.plot(x, g(c3), "^-", color=C_C3, ms=3, lw=1.0, label="network, only α_i3 as input")
            ax.plot(x, [sf1.get((s, k, round(lv, 2)), np.nan) for k, lv in L], "s-", color=C_SIMPLE, ms=3,
                    label="best simple method")
            ax.set_ylim(0, 1.05)
            if i == 0:
                ax.set_title(NOISE_EN[kind], fontsize=7.5)
            if i == nr_ - 1:
                ax.set_xlabel("noise level (% of amplitude)")
            if jj == 0:
                ax.set_ylabel(f"F1, {SER[s]}")
        ax = axs[i][3]
        R = (0.5, 1.0, 1.5, 2.0, 3.0)
        ax.plot(R, [res.get(("ensemble", s, "reseau", r, "aucun"), np.nan) for r in R], "o-", color=C_NET, ms=3)
        ax.plot(R, [res.get(("c3", s, "reseau", r, "aucun"), np.nan) for r in R], "^-", color=C_C3, ms=3, lw=1.0)
        mres = ("B1_unique", "B2_unique")
        if not any(k[2] == "B1_unique" for k in res):
            raise FileNotFoundError("resolution/ensemble/resultats.csv sans le réglage de l'article (relancer resolution.py)")
        ax.plot(R, [np.nanmax([res.get(("ensemble", s, m, r, "aucun"), np.nan) for m in mres])
                    for r in R], "s-", color=C_SIMPLE, ms=3)
        if i == 0:
            ax.set_title("resolution (clean maps)", fontsize=7)
        if i == nr_ - 1:
            ax.set_xlabel("resolution r (Å)")
    for i in range(nr_):
        for jj in range(4):
            letter(axs[i][jj], "abcdefghijkl"[4 * i + jj], dx=-0.2, dy=1.0)
    h, l = axs[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.07 if nr_ > 1 else 0.16, 1, 1))
    save(fig, name)
    plt.close(fig)


# ============================================================
# Fig. 5 : physique
# ============================================================
def frank_bilby_table():
    dets = read(os.path.join(EVAL, "detections.csv"))
    labels = je.read_labels()
    by = {}
    for d in dets:
        if d["serie"] in THEORY and d["methode"] == "reseau" and d["bruit"] == "aucun" and d["role"] in ("test", "gabarit"):
            by.setdefault((d["metal"], d["serie"], d["numero"]), []).append(d)
    out, pairs = [], []
    for (m, serie, num), dd in sorted(by.items(), key=lambda t: (t[0][1], t[0][0], float(t[1][0]["angle"]))):
        th, lx, alat = float(dd[0]["angle"]), float(dd[0]["lx_A"]), float(dd[0]["alat"])
        theo = THEORY[serie](th, alat)
        if theo is None:
            continue
        xs = np.sort([float(d["x_A"]) for d in dd])
        sp = np.diff(np.concatenate([xs, [xs[0] + lx]]))
        D_th, ba_th = theo
        nb = [np.sqrt(float(d["bx_A"]) ** 2 + float(d["by_A"]) ** 2 + float(d["bz_A"]) ** 2) / alat for d in dd]
        D_dxa = np.nan
        rows = [r for r in labels if (r["metal"], r["serie"], r["numero"]) == (m, serie, num)]
        if rows:
            try:
                j = je.Joint(m, serie, int(num), rows)
                ok = [l for l in j.labels if l["ok"] and abs(l["y"] - j.y_gb) < 25]
                D_dxa = j.lx / len(ok) if ok else np.nan
            except Exception as e:
                print(f"  DXA non lue pour {m} {SER[serie]} #{num} : {e}")
        out.append(dict(metal=m, serie=serie, numero=int(num), lx_A=round(lx, 3), angle=th, role=dd[0]["role"], n_pred=len(dd), D_pred_A=round(lx / len(dd), 3),
                        D_pred_et_A=round(float(np.std(sp)), 3), D_theorie_A=round(D_th, 3), D_dxa_A=round(D_dxa, 3),
                        erreur_relative=round(abs(lx / len(dd) - D_th) / D_th, 4),
                        b_pred_sur_a=round(float(np.mean(nb)), 4), b_theorie_sur_a=round(ba_th, 4)))
        pairs += [(m, th, float(x), D_th, serie) for x in sp]
    return out, pairs


def nse(pred, ref):
    pred, ref = np.asarray(pred), np.asarray(ref)
    return 1 - np.sum((pred - ref) ** 2) / np.sum((ref - ref.mean()) ** 2)


def fig5(plt):
    from scipy.optimize import curve_fit
    import physique as ph
    tab, pairs = frank_bilby_table()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "frank_bilby.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tab[0]))
        w.writeheader()
        w.writerows(tab)
    print("  Frank-Bilby (espacement moyen par joint = lx / N prédit ; [111] seulement jusqu'à 30°) :")
    for m, s in [(m, s) for s in ("stgb001", "stgb111") for m in ("Cu", "Al")]:
        t = [r for r in tab if r["metal"] == m and r["serie"] == s]
        p = [(m_, x, d) for m_, _, x, d, s_ in pairs if m_ == m and s_ == s]
        if not t:
            continue
        if s == "stgb111":
            for r in t:
                print(f"    {m} [111] θ = {r['angle']:.2f}° : lx = {r['lx_A']} Å, N prédit = {r['n_pred']}, N Frank = {r['lx_A'] / r['D_theorie_A']:.2f}, "
                      f"D prédit = {r['D_pred_A']} Å, D Frank = {r['D_theorie_A']} Å, D DXA = {r['D_dxa_A']} Å, "
                      f"erreur relative = {100 * r['erreur_relative']:.1f} %, |b|/a prédit = {r['b_pred_sur_a']}")
        print(f"    {m} {SER[s]} : {len(t)} joints, {len(p)} paires ; R² (Nash-Sutcliffe) par joint {nse([r['D_pred_A'] for r in t], [r['D_theorie_A'] for r in t]):.3f}, "
              f"par paire {nse([x for _, x, _ in p], [d for *_, d in p]):.3f} ; erreur relative médiane "
              f"{np.median([r['erreur_relative'] for r in t]):.3f} ; joints avec erreur > 10 % : "
              + (", ".join(f"{r['angle']:.2f}°" for r in t if r["erreur_relative"] > 0.10) or "aucun"))
    fig, axs = plt.subplots(2, 3, figsize=(W_FULL, 4.5))
    th = np.linspace(2, 88, 400)
    th111 = np.linspace(2, THETA_MAX_111, 200)
    T1 = lambda m: [r for r in tab if r["metal"] == m and r["serie"] == "stgb001"]
    T3 = lambda m: [r for r in tab if r["metal"] == m and r["serie"] == "stgb111"]
    # (a) espacement contre angle
    ax = axs[0][0]
    for m in ("Cu", "Al"):
        a = 3.615 if m == "Cu" else 4.05
        ax.plot(th, [theory_001(t, a)[0] for t in th], "-", color=C_METAL[m], lw=1, alpha=0.6)
        ax.plot(th111, [theory_111(t, a)[0] for t in th111], "--", color=C_METAL[m], lw=1, alpha=0.6)
        t = T1(m)
        ax.errorbar([r["angle"] for r in t], [r["D_pred_A"] for r in t], yerr=[r["D_pred_et_A"] for r in t], fmt="o",
                    ms=3.5, color=C_METAL[m], mec="white", mew=0.5, elinewidth=0.6, label=f"{m} [001]")
        ax.plot([r["angle"] for r in t], [r["D_dxa_A"] for r in t], "o", ms=6, mfc="none", mec=C_METAL[m], mew=0.6)
        t = T3(m)
        if t:
            ax.errorbar([r["angle"] for r in t], [r["D_pred_A"] for r in t], yerr=[r["D_pred_et_A"] for r in t], fmt="^",
                        ms=4, color=C_METAL[m], mec="black", mew=0.5, elinewidth=0.6, label=f"{m} [111]")
            ax.plot([r["angle"] for r in t], [r["D_dxa_A"] for r in t], "^", ms=7, mfc="none", mec=C_METAL[m], mew=0.6)
    ax.plot([], [], "o", ms=6, mfc="none", mec="0.3", mew=0.6, label="DXA (open)")
    ax.axvline(45, color="0.5", lw=0.6, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("misorientation θ (°)")
    ax.set_ylabel("dislocation spacing D (Å)")
    ax.set_title("Frank–Bilby, [001] and [111]", fontsize=7.5)
    ax.legend(fontsize=5.5, ncol=2)
    # (b) parité
    ax = axs[0][1]
    lim = [2, 60]
    ax.plot(lim, lim, "-", color="0.5", lw=0.7)
    for m in ("Cu", "Al"):
        p = [(x, d) for m_, _, x, d, s_ in pairs if m_ == m and s_ == "stgb001"]
        t = T1(m)
        ax.plot([d for _, d in p], [x for x, _ in p], ".", ms=2, color=C_METAL[m], alpha=0.35)
        ax.plot([r["D_theorie_A"] for r in t], [r["D_pred_A"] for r in t], "o", ms=3.5, color=C_METAL[m], mec="white", mew=0.5,
                label=f"{m} [001]: R² = {nse([r['D_pred_A'] for r in t], [r['D_theorie_A'] for r in t]):.3f}")
        t = T3(m)
        if t:
            ax.plot([r["D_theorie_A"] for r in t], [r["D_pred_A"] for r in t], "^", ms=4, color=C_METAL[m], mec="black", mew=0.5,
                    label=f"{m} [111]: max. error {100 * max(r['erreur_relative'] for r in t):.0f} %")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator([3, 5, 10, 20, 40]))
        axis.set_minor_locator(NullLocator())
        axis.set_major_formatter(ScalarFormatter())
    ax.set_xlabel("Frank–Bilby spacing (Å)")
    ax.set_ylabel("predicted spacing (Å)")
    ax.legend(fontsize=6)
    # (c) |b| prédit
    ax = axs[0][2]
    for m in ("Cu", "Al"):
        t = T1(m)
        ax.plot([r["angle"] for r in t], [r["b_pred_sur_a"] for r in t], "o", ms=3.5, color=C_METAL[m], mec="white", mew=0.5, label=f"{m} [001]")
        t = T3(m)
        if t:
            ax.plot([r["angle"] for r in t], [r["b_pred_sur_a"] for r in t], "^", ms=4, color=C_METAL[m], mec="black", mew=0.5, label=f"{m} [111]")
    ax.plot([0, THETA_MAX_111], [2 ** -0.5] * 2, "--", color="0.4", lw=0.8)
    ax.plot([0, 45, 45, 90], [1, 1, 2 ** -0.5, 2 ** -0.5], "-", color="0.4", lw=0.8, label="a⟨100⟩ → ½⟨110⟩")
    ax.set_ylim(0.25, 1.2)
    ax.set_xlabel("misorientation θ (°)")
    ax.set_ylabel("predicted |b| / a")
    ax.legend(fontsize=5.5, ncol=2, loc="lower left")
    # (d) erreur relative
    ax = axs[1][0]
    for m in ("Cu", "Al"):
        t = T1(m)
        ax.plot([r["angle"] for r in t], [100 * r["erreur_relative"] for r in t], "o", ms=3.5, color=C_METAL[m], mec="white", mew=0.5, label=f"{m} [001]")
        t = T3(m)
        if t:
            ax.plot([r["angle"] for r in t], [100 * r["erreur_relative"] for r in t], "^", ms=4, color=C_METAL[m], mec="black", mew=0.5, label=f"{m} [111]")
    ax.axvline(45, color="0.5", lw=0.6, ls=":")
    ax.set_xlabel("misorientation θ (°)")
    ax.set_ylabel("relative spacing error (%)")
    ax.legend(fontsize=6)
    # (e) Read-Shockley [001]
    ax = axs[1][1]
    E = read(os.path.join(REV, "energie_atomes", "energies_joints.csv"))
    for metal, s, name, ba, tmax, pts in ph.low_angle_sets(E):
        if s != "stgb001":
            continue
        t, g = np.array(pts).T
        try:
            (g0, A), _ = curve_fit(ph.rs, t, g, p0=(g.max() / t.max(), 1.0), maxfev=20000)
        except RuntimeError:
            continue
        tt = np.linspace(t.min() * 0.6, t.max() * 1.05, 100)
        filled = name == "θ"
        ax.plot(np.degrees(t), g, "o", ms=3.5, color=C_METAL[metal], mec=C_METAL[metal], mfc=C_METAL[metal] if filled else "white")
        ax.plot(np.degrees(tt), ph.rs(tt, g0, A), "-" if filled else "--", color=C_METAL[metal], lw=1,
                label=f"{metal}, {'θ' if filled else '90° − θ'}")
    ax.set_xlabel("angle from the reference (°)")
    ax.set_ylabel("γ (mJ m$^{-2}$)")
    ax.set_title("Read–Shockley, [001]", fontsize=7.5)
    ax.legend(fontsize=5.8)
    # (f) E_d / K
    ax = axs[1][2]
    Ed = [r for r in read(os.path.join(REV, "physique", "energie_par_dislocation.csv"))
          if r["serie"] in ("stgb001", "stgb111") and fnum(r["D_sur_b"]) >= 1.5]
    mk = {"stgb001": "o", "stgb111": "^"}
    for metal in ("Cu", "Al"):
        for s in ("stgb001", "stgb111"):
            rr = [r for r in Ed if r["metal"] == metal and r["serie"] == s]
            if len(rr) < 4:
                continue
            x = np.log([fnum(r["D_sur_b"]) for r in rr])
            y = np.array([fnum(r["Ed_sur_K"]) for r in rr])
            p, c = np.polyfit(x, y, 1)
            ax.plot(x, y, mk[s], ms=3.5, color=C_METAL[metal], mec="white", mew=0.5)
            xx = np.linspace(x.min(), x.max(), 20)
            ax.plot(xx, p * xx + c, "-" if s == "stgb001" else "--", color=C_METAL[metal], lw=1,
                    label=f"{metal} {SER[s]}: slope {p:.2f}")
    ax.set_xlabel("ln(D / b)   (predicted D and |b|)")
    ax.set_ylabel("E$_d$ / K")
    ax.set_title("Energy per predicted dislocation", fontsize=7.5)
    ax.legend(fontsize=5.8)
    for k, ax in enumerate(axs.flat):
        letter(ax, "abcdef"[k], dx=-0.25)
    fig.tight_layout()
    save(fig, "fig5_physique")
    plt.close(fig)


# ============================================================
# Fig. 6 : grands angles
# ============================================================
def fig6(plt, example):
    import analyse_grands_angles as ag
    S = read(os.path.join(EVAL, "grands_angles", "synthese.csv"))
    fig = plt.figure(figsize=(W_FULL, 2.5))
    gs = fig.add_gridspec(1, 3, wspace=0.4)
    # (a) joints avec référence : calibration
    ax = fig.add_subplot(gs[0, 0])
    for juste, c, lab in (("oui", C_NET, "prediction matches reference"), ("non", "#ec4647", "prediction disagrees")):
        rr = [r for r in S if r["juste"] == juste and r["S20"] != "" and r["rang_energie_reseau_coeur"] != ""]
        ax.plot([fnum(r["rang_energie_reseau_coeur"]) for r in rr], [fnum(r["S20"]) for r in rr], "o", ms=3.5,
                color=c, mec="white", mew=0.5, alpha=0.85, label=f"{lab} (n = {len(rr)})")
        nf = sum(r["signature_fiable"] == "oui" for r in rr)
        print(f"  calibration : {lab} : {len(rr)} joints, dont {nf} signalés fiables ; "
              f"S20 >= 0,8 : {sum(fnum(r['S20']) >= 0.8 for r in rr)} ; rang cœur > 0,5 : {sum(fnum(r['rang_energie_reseau_coeur']) > 0.5 for r in rr)}")
    ax.axhline(ag.THR["S20"], color="0.5", lw=0.6, ls=":")
    ax.axvline(0.5, color="0.5", lw=0.6, ls=":")
    ax.set_xlabel("energy rank at predicted cores")
    ax.set_ylabel("S20 (stability under 20 % noise)")
    ax.set_title("With a reference", fontsize=7.5)
    ax.legend(fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1)
    letter(ax, "a", dx=-0.28)
    # (b) joints sans référence
    ax = fig.add_subplot(gs[0, 1])
    mk = {"stgb001": "o", "stgb110": "s", "stgb111": "^"}
    for s in mk:
        rr = [r for r in S if r["reference"] == "aucune" and r["serie"] == s and r["rang_energie_reseau_coeur"] != ""]
        for fiable, fc in (("oui", None), ("non", "white")):
            q = [r for r in rr if r["signature_fiable"] == fiable]
            ax.plot([fnum(r["angle"]) for r in q], [fnum(r["rang_energie_reseau_coeur"]) for r in q], mk[s], ms=3.8,
                    color=C_NET, mfc=fc or C_NET, mew=0.7, label=f"{SER[s]}, {'reliable' if fiable == 'oui' else 'not flagged'}" if q else None)
    ax.axhline(0.5, color="0.5", lw=0.6, ls=":")
    ax.text(0.57, 0.49, "random", transform=ax.get_yaxis_transform(), fontsize=6, color="0.4", ha="center", va="top")
    ax.set_xlabel("misorientation θ (°)")
    ax.set_ylabel("energy rank at predicted cores")
    ax.set_title("Without a reference", fontsize=7.5)
    ax.legend(fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1)
    letter(ax, "b", dx=-0.28)
    # (c) profil d'énergie d'un exemple
    ax = fig.add_subplot(gs[0, 2])
    m, s, num = example.split("_")
    dd = [d for d in read(os.path.join(EVAL, "detections.csv")) if d["methode"] == "reseau" and d["bruit"] == "aucun"
          and (d["metal"], d["serie"], d["numero"]) == (m, s, num)]
    lx = float(dd[0]["lx_A"]) if dd else np.nan
    xs_e, prof, peaks = ag.energy_profile(example, lx)
    if prof is None:
        raise FileNotFoundError(f"energie_atomes/{example}.npz")
    core = ag.energy_profile.core
    ax.plot(xs_e, prof, "-", color="0.35", lw=0.9, label="excess energy (0.5 Å bins)")
    ax.plot(xs_e, core, "-", color="black", lw=1.4, label="core scale (1.5 Å)")
    for d in dd:
        if abs(float(d["y_A"]) - float(d["y_joint_A"])) < ag.E_HALF:
            f = je.FAMILIES.index(d["famille"]) if d["famille"] in je.FAMILIES else None
            ax.axvline(float(d["x_A"]), color=FAM_COL[f] if f is not None else "0.5", lw=1.2, alpha=0.9)
    r0 = [r for r in S if (r["metal"], r["serie"], r["numero"]) == (m, s, num)]
    ttl = f"{m} {SER[s]} θ = {float(r0[0]['angle']):.1f}°" if r0 else example
    if r0 and r0[0]["rang_energie_reseau_coeur"] != "":
        ttl += f"\ncore-scale energy rank {float(r0[0]['rang_energie_reseau_coeur']):.2f}"
    ax.set_title(ttl, fontsize=7.5)
    ax.set_xlabel("x along the boundary (Å)")
    ax.set_ylabel("excess energy (eV Å$^{-1}$)")
    ax.set_xlim(0, lx)
    ax.set_ylim(top=np.nanmax(prof) * 1.25)
    ax.legend(fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=1)
    letter(ax, "c", dx=-0.28)
    save(fig, "fig6_grands_angles")
    plt.close(fig)


# ============================================================
# Tableau 1 : jeu de données
# ============================================================
def table1():
    J = read(os.path.join(os.path.dirname(je.LABELS), "joints.csv"))
    L = je.read_labels()
    out = []
    for m in ("Cu", "Al"):
        for s in ("stgb001", "stgb110", "stgb111"):
            jj = [r for r in J if r["metal"] == m and r["serie"] == s]
            role = lambda rl: [r for r in jj if r["role"] == rl]
            with_dxa = [r for r in role("test") if r.get("n_fiables") not in ("", "0", None)]
            cores = lambda rr: sum(int(r["n_fiables"] or 0) for r in rr if r.get("n_fiables") not in ("", None))
            ang = [float(r["angle"]) for r in jj if r.get("angle") not in ("", None)]
            out.append(dict(metal=m, serie=SER[s], joints=len(jj), angle_min=round(min(ang), 2) if ang else "",
                            angle_max=round(max(ang), 2) if ang else "", gabarits=len(role("gabarit")),
                            coeurs_gabarits=cores(role("gabarit")), test=len(role("test")), test_avec_dxa=len(with_dxa),
                            coeurs_test=cores(with_dxa), nye_invalide=len(role("nye_invalide"))))
    with open(os.path.join(OUT, "tableau1_donnees.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("  Tableau 1 (joints, gabarits, test, test avec DXA, cœurs) :")
    for r in out:
        print("   ", " ".join(f"{k}={v}" for k, v in r.items()))


# ============================================================
# Informations supplémentaires : tableaux LaTeX écrits à partir des .csv (figures_npj/annexes/)
# ============================================================
ANN = os.path.join(OUT, "annexes")
COND6 = [("aucun", 0.0), ("blanc", 0.2), ("blanc", 0.5), ("correle", 0.2), ("correle", 0.5), ("rayures", 0.2), ("rayures", 0.5)]
COND_EN = {"aucun": "clean", "blanc": "white", "correle": "correlated", "rayures": "stripes"}


def cond_label(k, lv):
    return "clean" if k == "aucun" else f"{COND_EN[k]} {int(round(100 * lv))}\\%"


def f3(x, nd=3):
    x = fnum(x)
    return "--" if np.isnan(x) else f"{x:.{nd}f}"


def write_tex(name, txt):
    os.makedirs(ANN, exist_ok=True)
    with open(os.path.join(ANN, name), "w") as fh:
        fh.write(txt)
    print(f"  -> figures_npj/annexes/{name}")


def ann_parametres():
    rows = ["\\begin{tabular}{cccccc}", "\\toprule",
            "\\multicolumn{3}{c}{B1: $\\sigma$, threshold, min. distance} & \\multicolumn{3}{c}{B2: $\\sigma$, threshold, min. area} \\\\",
            "\\midrule"]
    for r in read(os.path.join(REV, "reglage_unique", "parametres.csv")):
        if r["reglage"] != "unique":                     # seul réglage utilisé dans l'article
            continue
        rows.append(f"{r['B1_sigma']} & {r['B1_rel']} & {r['B1_dmin']} & {r['B2_sigma']} & {r['B2_rel']} & {r['B2_amin']} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    write_tex("tabS_parametres.tex", "\n".join(rows) + "\n")


def ann_oracle():
    """Contrôle défavorable au réseau : méthodes simples re-réglées en connaissant le bruit du test (oracle), en SI seulement."""
    net = net_table(os.path.join(EVAL, "resume.csv"))
    uni, _ = simple_unique()
    ora = {}
    for r in read(os.path.join(REV, "reglage_methodes_simples", "comparaison.csv")):
        if r["methode"] in ("B1_regle", "B2_regle"):
            k = (r.get("serie", ""), r["bruit"], round(float(r["niveau"]), 2))
            ora[k] = max(ora.get(k, 0.0), fnum(r["f1"]))
    rows = ["\\begin{tabular}{lcccccc}", "\\toprule",
            "Condition & \\multicolumn{3}{c}{$F_1$, all axes} & \\multicolumn{3}{c}{$F_1$, [110]} \\\\",
            " & network & simple & simple, oracle & network & simple & simple, oracle \\\\", "\\midrule"]
    lvls = [("aucun", 0.0)] + [(k, lv) for k in ("blanc", "correle", "rayures") for lv in (0.1, 0.2, 0.3, 0.5)]
    for k, lv in lvls:
        cells = []
        for s in ("", "stgb110"):
            key = (s, k, round(lv, 2))
            cells += [f3(net[key]["f1"]) if net and key in net else "--", f3(uni.get(key)), f3(ora.get(key))]
        rows.append(f"{cond_label(k, lv)} & " + " & ".join(cells) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    write_tex("tabS_oracle.tex", "\n".join(rows) + "\n")


def ann_tirages():
    T = read(os.path.join(REV, "pr_tirages", "tirages.csv"))
    d = {(r["bruit"], round(float(r["niveau"]), 2), r["serie"], r["methode"]): (lambda v: (float(np.mean(v)), float(np.std(v, ddof=1))))([float(x) for x in r["tirages"].split()]) for r in T}
    uni = any(r["methode"] == "B1_unique" for r in T)
    if not uni:
        raise FileNotFoundError("pr_tirages/tirages.csv sans le réglage de l'article (relancer pr_et_tirages.py)")
    m1, m2 = "B1_unique", "B2_unique"
    rows = ["\\begin{tabular}{llccc}", "\\toprule", "Axes & Condition & network & B1 & B2 \\\\", "\\midrule"]
    for s, lab in (("toutes", "all"), ("stgb110", "[110]"), ("stgb111", "[111]")):
        for k in ("blanc", "correle", "rayures"):
            for lv in (0.2, 0.5):
                cell = lambda m: (lambda v: "--" if v is None else f"${v[0]:.3f}\\pm{v[1]:.3f}$")(d.get((k, lv, s, m)))
                rows.append(f"{{{lab}}} & {cond_label(k, lv)} & {cell('reseau')} & {cell(m1)} & {cell(m2)} \\\\")
        rows.append("\\midrule" if s != "stgb111" else "\\bottomrule")
    rows.append("\\end{tabular}")
    write_tex("tabS_tirages.tex", "\n".join(rows) + "\n")


def ann_resolution():
    """Test de résolution : réseau (ensemble, α_i3 seul) contre méthodes simples (réglage de l'article, le seul utilisé)."""
    res = {}
    for tag in ("ensemble", "c3"):
        p = os.path.join(REV, "resolution", tag, "resultats.csv")
        for r in read(p):
            res[(tag, r.get("serie", ""), r["methode"], round(float(r["resolution"]), 2), r["bruit"])] = r
    if not any(k[2] == "B1_unique" for k in res):
        raise FileNotFoundError("resolution/ensemble/resultats.csv sans réglage unique (relancer resolution.py)")
    def get(tag, s, m, r, k, key):
        v = res.get((tag, s, m, r, k))
        return fnum(v[key]) if v else np.nan
    def best(s, ms, r, k):
        v = [get("ensemble", s, m, r, k, "f1") for m in ms]
        v = [x for x in v if not np.isnan(x)]
        return max(v) if v else np.nan
    rows = ["\\begin{tabular}{llccccccc}", "\\toprule",
            "Axes & $r$, noise & \\multicolumn{3}{c}{$F_1$} & \\multicolumn{2}{c}{Family} & \\multicolumn{2}{c}{$|\\Delta\\mathbf{b}|$ (\\AA)} \\\\",
            " & & Net & Net, $\\alpha_{i3}$ & Simple & Net & Simple & Net & Simple \\\\", "\\midrule"]
    for s, lab in (("", "all"), ("stgb110", "[110]")):
        for r in (0.5, 1.0, 1.5, 2.0, 3.0):
            for k in ("aucun", "blanc"):
                noise = "clean" if k == "aucun" else "white 20\\%"
                cells = [f3(get("ensemble", s, "reseau", r, k, "f1")), f3(get("c3", s, "reseau", r, k, "f1")),
                         f3(best(s, ("B1_unique", "B2_unique"), r, k)),
                         f3(get("ensemble", s, "reseau", r, k, "famille")), f3(get("ensemble", s, "B1+integrale_unique", r, k, "famille")),
                         f3(get("ensemble", s, "reseau", r, k, "erreur_b_A")), f3(get("ensemble", s, "B1+integrale_unique", r, k, "erreur_b_A"))]
                rows.append(f"{{{lab}}} & {r:.1f}~\\AA, {noise} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule" if s == "" else "\\bottomrule")
    rows.append("\\end{tabular}")
    write_tex("tabS_resolution.tex", "\n".join(rows) + "\n")


def ann_sanspaires():
    sp = net_table(os.path.join(REV, "evaluation", "sanspaires", "resume.csv"))
    ens = net_table(os.path.join(REV, "evaluation", "graine_0", "resume.csv"))   # même graine (0), avec paires : comparaison équitable
    if not sp:
        write_tex("tabS_sanspaires.tex", "\\textit{The model without synthetic close pairs was not available when this table was generated.}\n")
        return
    rows = ["\\begin{tabular}{lcccccccc}", "\\toprule",
            "Condition & \\multicolumn{2}{c}{$F_1$ all} & \\multicolumn{2}{c}{$F_1$ [110]} & \\multicolumn{2}{c}{Family} & \\multicolumn{2}{c}{$|\\Delta\\mathbf{b}|$ (\\AA)} \\\\",
            " & with & without & with & without & with & without & with & without \\\\", "\\midrule"]
    for k, lv in COND6:
        c = []
        for key, q in ((("", k, lv), "f1"), (("stgb110", k, lv), "f1"), (("", k, lv), "famille"), (("", k, lv), "erreur_b_A")):
            c += [f3(ens[key][q]) if ens and key in ens else "--", f3(sp[key][q]) if key in sp else "--"]
        rows.append(f"{cond_label(k, lv)} & " + " & ".join(c) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    write_tex("tabS_sanspaires.tex", "\n".join(rows) + "\n")


def ann_eam():
    E = read(os.path.join(REV, "energie_atomes", "energies_joints.csv"))
    rows = ["\\begin{tabular}{llcccc}", "\\toprule",
            "Metal & Axis & Boundaries & $\\gamma/\\gamma_{\\mathrm{Tschopp}}$, median & min--max & $E_{\\mathrm{coh}}$ (eV), median \\\\", "\\midrule"]
    for m in ("Cu", "Al"):
        for s in ("stgb001", "stgb110", "stgb111"):
            rr = [r for r in E if r["metal"] == m and r["serie"] == s]
            q = np.array([fnum(r["rapport"]) for r in rr]); q = q[~np.isnan(q)]
            ec = np.array([fnum(r["E_cristal_eV"]) for r in rr])
            if len(q):
                rows.append(f"{m} & {SER[s]} & {len(rr)} & {np.median(q):.4f} & {q.min():.4f}--{q.max():.4f} & {np.median(ec):.4f} \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    write_tex("tabS_eam.tex", "\n".join(rows) + "\n")


def ann_parjoint():
    P = [r for r in read(os.path.join(EVAL, "par_joint.csv")) if r["methode"] == "reseau" and r["bruit"] == "aucun"]
    fb = {}
    p = os.path.join(OUT, "espacements_tous.csv")
    if os.path.exists(p):
        fb = {(r["metal"], r["serie"], str(r["numero"])): r for r in read(p)}
    ndet = {}
    for d in read(os.path.join(EVAL, "detections.csv")):
        if d["methode"] == "reseau" and d["bruit"] == "aucun":
            c = (d["metal"], d["serie"], str(d["numero"]))
            ndet[c] = ndet.get(c, 0) + 1
    role_en = {"test": "test", "gabarit": "template", "nye_invalide": "outside"}
    ref_en = {"dxa": "DXA", "cristallo_001": "Frank", "aucune": "none"}
    P.sort(key=lambda r: (r["serie"], r["metal"] != "Cu", fnum(r["angle"])))
    rows = ["\\begin{longtable}{llrrllrrrrrrr}",
            "\\caption{Results of the ensemble network on every boundary, clean maps. Role: template (training), test, or outside the "
            "validity domain. Reference: DXA lines, Frank's formula ([001] without DXA) or none. $N_{\\mathrm{pred}}$: number of "
            "predicted dislocations within $\\pm25$~\\AA{} of the boundary. $N_{\\mathrm{FB}}$: number expected from Frank's formula "
            "(nearest reference, crystal or $\\Sigma3$; templates: --). $N_{\\mathrm{DXA}}$: reliable DXA labels. TP, FP, FN: matched, extra and missed dislocations against DXA; detections within 4~\\AA{} of an uncertain DXA label are ignored, so that TP$+$FP can be smaller than $N_{\\mathrm{pred}}$. Family: fraction of TP with the DXA family. "
            "$|\\Delta\\mathbf{b}|$: median Burgers-vector error (\\AA).}\\label{tab:S_parjoint}\\\\",
            "\\toprule",
            "Metal & Axis & \\# & $\\theta$ ($^\\circ$) & Role & Ref. & $N_{\\mathrm{pred}}$ & $N_{\\mathrm{FB}}$ & $N_{\\mathrm{DXA}}$ & TP & FP & FN & Family / $|\\Delta\\mathbf{b}|$ \\\\",
            "\\midrule", "\\endfirsthead",
            "\\toprule",
            "Metal & Axis & \\# & $\\theta$ ($^\\circ$) & Role & Ref. & $N_{\\mathrm{pred}}$ & $N_{\\mathrm{FB}}$ & $N_{\\mathrm{DXA}}$ & TP & FP & FN & Family / $|\\Delta\\mathbf{b}|$ \\\\",
            "\\midrule", "\\endhead", "\\bottomrule", "\\endfoot"]
    for r in P:
        n_pred = ndet.get((r["metal"], r["serie"], str(r["numero"])), 0)      # toutes les détections, y compris près d'une étiquette incertaine
        nfb = "--"
        if (r["metal"], r["serie"], str(r["numero"])) in fb:
            f = fb[(r["metal"], r["serie"], str(r["numero"]))]
            nfb = f"{fnum(f['N_reference_proche']):.0f}" if np.isfinite(fnum(f["N_reference_proche"])) else "--"
        dxa = r["reference"] == "dxa"
        fam = f"{f3(r['famille'], 2)} / {f3(r['erreur_b_A'], 2)}" if dxa and r["famille"] not in ("", "nan") else "--"
        rows.append(f"{r['metal']} & {SER[r['serie']]} & {r['numero']} & {fnum(r['angle']):.2f} & {role_en.get(r['role'], r['role'])} & "
                    f"{ref_en.get(r['reference'], r['reference'])} & {n_pred} & {nfb} & "
                    + (f"{r['n_dxa']} & {r['vp']} & {r['fp']} & {r['fn']}" if dxa else "-- & -- & -- & --") + f" & {fam} \\\\")
    rows.append("\\end{longtable}")
    write_tex("tabS_parjoint.tex", "\n".join(rows) + "\n")


def ann_cartes():
    d = os.path.join(OUT, "supp_joints")
    if not os.path.isdir(d):
        write_tex("figS_cartes.tex", "\\textit{Run figures\\_article.py with --supp to produce the maps of all boundaries.}\n")
        return
    names = sorted([f[:-4] for f in os.listdir(d) if f.endswith(".png")],
                   key=lambda t: (t.split("_")[1], t.split("_")[0] != "Cu", int(t.split("_")[2])))
    out = []
    for i in range(0, len(names), 4):
        grp = names[i:i + 4]
        out.append("\\begin{figure}[p]\\centering")
        for n in grp:
            out.append(f"\\includegraphics[width=\\textwidth,height=0.21\\textheight,keepaspectratio]{{supp_joints/{n}}}\\\\[2pt]")
        first, last = grp[0].replace("_", " "), grp[-1].replace("_", " ")
        out.append(f"\\caption{{Maps of the boundaries with DXA lines ({first} to {last}). Same conventions as Fig.~\\ref{{M-fig:examples}}.}}")
        out.append("\\end{figure}\\clearpage")
    write_tex("figS_cartes.tex", "\n".join(out) + "\n")


def ann_graines():
    """Dispersion entre graines : F1, famille et |Δb| de chaque réseau seul (graines 0, 1, 2), leur moyenne ± écart-type,
    et l'ensemble (moyenne des cartes de sortie des 3 réseaux, utilisé dans tout l'article)."""
    ens = net_table(os.path.join(EVAL, "resume.csv"))
    seeds = [net_table(os.path.join(REV, "evaluation", f"graine_{g}", "resume.csv")) for g in range(3)]
    if ens is None or any(t is None for t in seeds):
        raise FileNotFoundError("evaluation/graine_*/resume.csv ou evaluation/complet/resume.csv")
    # comparaison globale : tous axes confondus, cartes propres puis chaque bruit à chaque niveau (comme la Fig. 6)
    conds = [("", "aucun", 0.0)] + [("", k, lv) for k in ("blanc", "correle", "rayures") for lv in (0.1, 0.2, 0.3, 0.5)]
    nom_b = {"aucun": "clean", "blanc": "white", "correle": "correlated", "rayures": "stripes"}
    rows = ["\\begin{tabular}{llcccccccc}", "\\toprule",
            "Axes & Maps & \\multicolumn{5}{c}{$F_1$} & \\multicolumn{2}{c}{Family} & $|\\Delta\\mathbf{b}|$ (\\AA) \\\\",
            " & & Seed 0 & Seed 1 & Seed 2 & Seeds & Ensemble & Seeds & Ensemble & Seeds / Ensemble \\\\", "\\midrule"]
    ms = lambda v: f"{np.nanmean(v):.3f} $\\pm$ {np.nanstd(v, ddof=1):.3f}" if np.isfinite(v).sum() > 1 else "--"
    print("  graines (F1 seul / moyenne ± écart-type / ensemble) :")
    for k in conds:
        if k not in ens:
            continue
        f1 = np.array([fnum(t[k]["f1"]) if k in t else np.nan for t in seeds])
        fa = np.array([fnum(t[k]["famille"]) if k in t else np.nan for t in seeds])
        db = np.array([fnum(t[k]["erreur_b_A"]) if k in t else np.nan for t in seeds])
        cond = nom_b[k[1]] + ("" if k[1] == "aucun" else f" {100 * k[2]:.0f}\\%")
        rows.append(f"{{{SER[k[0]]}}} & {cond} & " + " & ".join(f3(x) for x in f1) + f" & {ms(f1)} & {f3(ens[k]['f1'])} & "
                    f"{ms(fa)} & {f3(ens[k]['famille'])} & {ms(db)} / {f3(ens[k]['erreur_b_A'])} \\\\")
        print(f"    {SER[k[0]]:9s} {cond:16s} F1 {', '.join(f3(x) for x in f1)} ; {np.nanmean(f1):.3f} ± {np.nanstd(f1, ddof=1):.3f} ; ensemble {f3(ens[k]['f1'])}"
              f" | famille {np.nanmean(fa):.3f} ± {np.nanstd(fa, ddof=1):.3f} (ens. {f3(ens[k]['famille'])})"
              f" | |Δb| {np.nanmean(db):.3f} ± {np.nanstd(db, ddof=1):.3f} Å (ens. {f3(ens[k]['erreur_b_A'])})")
    rows += ["\\bottomrule", "\\end{tabular}"]
    write_tex("tabS_graines.tex", "\n".join(rows) + "\n")


def annexes():
    for name, f in (("paramètres", ann_parametres), ("oracle", ann_oracle), ("tirages", ann_tirages), ("résolution", ann_resolution),
                    ("sans paires", ann_sanspaires), ("EAM", ann_eam), ("joint par joint", ann_parjoint), ("cartes", ann_cartes), ("graines", ann_graines)):
        try:
            f()
        except FileNotFoundError as e:
            print(f"  annexe {name} SAUTÉE : fichier absent {e}")
        except Exception:
            print(f"  annexe {name} : ÉCHEC")
            traceback.print_exc()


# ============================================================
# Espacements sur TOUTE la plage angulaire, un graphique par axe ([001], [110], [111])
# ============================================================
# Références de Frank-Bilby : (angle de la référence θ0, |b|/a, nom, domaine où la référence est la plus proche).
# D = |b| / (2 sin(|θ - θ0| / 2)). Ce sont des HYPOTHÈSES de départ : les résultats diront lesquelles décrivent les joints.
SQ2, SQ3, SQ6 = np.sqrt(2), np.sqrt(3), np.sqrt(6)
REFS = {
    "stgb001": [(0.0, 1.0, "crystal, a⟨100⟩", (0, 45)),
                (90.0, 1 / SQ2, "crystal rotated 90°, ½⟨110⟩", (45, 90))],
    "stgb111": [(0.0, 1 / SQ2, "crystal, ½⟨110⟩", (0, 30)),
                (60.0, 1 / SQ6, "Σ3 (60°), a/6⟨112⟩", (30, 60))],
    "stgb110": [(0.0, 0.25, "crystal, ½⟨110⟩ split into 2 Shockley partials", (0, 35.26)),   # a/2 normale au plan, 2 partielles par parfaite
                (70.53, 1 / SQ6, "Σ3 (70.53°), a/6⟨112⟩", (35.26, 70.53)),
                (109.47, 1 / SQ3, "Σ3 (109.47°), a/3⟨111⟩", (109.47, 144.74)),
                (180.0, 1 / SQ2, "crystal rotated 180°, ½⟨110⟩", (144.74, 180))],
}
# Familles attendues pour chaque référence : liste (indice dans je.FAMILIES, fraction du nombre attendu).
# Une référence à deux familles donne un rectangle en deux parties superposées, chacune à sa couleur.
FAM_REF = {"crystal, a⟨100⟩": [(6, 1.0)], "crystal rotated 90°, ½⟨110⟩": [(5, 1.0)], "crystal, ½⟨110⟩": [(5, 1.0)],
           "Σ3 (60°), a/6⟨112⟩": [(2, 1.0)], "crystal, ½⟨110⟩ split into 2 Shockley partials": [(2, 1.0)],
           "Σ3 (70.53°), a/6⟨112⟩": [(2, 1.0)], "Σ3 (109.47°), a/3⟨111⟩": [(4, 1.0)], "crystal rotated 180°, ½⟨110⟩": [(5, 1.0)]}
PERIODE = {"stgb001": 90.0, "stgb110": 180.0, "stgb111": 120.0}   # rotation de symétrie autour de l'axe
AXE_MAX = {"stgb001": 90.0, "stgb110": 180.0, "stgb111": 60.0}
LS_REF = ["-", "--", "-.", ":"]


def theta_min(serie, th):
    """Plus petit angle équivalent par la symétrie de l'axe (pour le contenu de Burgers total de Frank)."""
    P = PERIODE[serie]
    t = th % P
    return min(t, P - t)


def espacements_table():
    """Une ligne par joint non vu à l'entraînement (test et hors domaine ; gabarits exclus) : réseau et DXA, espacement, contenu de Burgers, familles."""
    P = [r for r in read(os.path.join(EVAL, "par_joint.csv")) if r["methode"] == "reseau" and r["bruit"] == "aucun"]
    n_gab = sum(r["role"] == "gabarit" for r in P)
    P = [r for r in P if r["role"] != "gabarit"]          # gabarits exclus : le réseau les a vus à l'entraînement
    print(f"  {n_gab} gabarits (joints d'entraînement) exclus ; {len(P)} joints tracés")
    dets = [d for d in read(os.path.join(EVAL, "detections.csv")) if d["methode"] == "reseau" and d["bruit"] == "aucun"]
    by = {}
    for d in dets:
        by.setdefault((d["metal"], d["serie"], str(d["numero"])), []).append(d)
    labels = je.read_labels()
    lab = {}
    for r in labels:
        lab.setdefault((r["metal"], r["serie"], str(r["numero"])), []).append(r)
    out = []
    for r in sorted(P, key=lambda r: (r["serie"], r["metal"], fnum(r["angle"]))):
        m, s, n, th = r["metal"], r["serie"], str(r["numero"]), fnum(r["angle"])
        dd = by.get((m, s, n), [])
        rows = lab.get((m, s, n), [])
        try:
            j = je.Joint(m, s, int(n), rows)
        except Exception as e:
            print(f"  carte non lue pour {m} {SER[s]} #{n} : {e}")
            continue
        lx, a = j.lx, j.alat
        xs = np.sort([float(d["x_A"]) for d in dd])
        sp = np.diff(np.concatenate([xs, [xs[0] + lx]])) if len(xs) else np.array([])
        bp = np.array([[float(d["bx_A"]), float(d["by_A"]), float(d["bz_A"])] for d in dd]).reshape(-1, 3)
        L = [l for l in j.labels if abs(l["y"] - j.y_gb) < 25]
        bd = np.array([l["b"] for l in L]).reshape(-1, 3)
        fam = {f: sum(d["famille"] == je.FAMILIES[k] for d in dd) for k, f in enumerate(je.FAMILIES)}
        famd = {f: sum(l["ok"] and l["fam"] == k for l in L) for k, f in enumerate(je.FAMILIES)}
        tm = theta_min(s, th)
        refs = REFS[s]
        k0 = min(range(len(refs)), key=lambda k: abs(th - refs[k][0]))      # référence la plus proche
        t0, ba, nom, _ = refs[k0]
        dth = abs(th - t0)
        D_ref = ba * a / (2 * np.sin(np.radians(dth) / 2)) if dth > 0.01 else np.nan
        row = dict(metal=m, serie=s, numero=int(n), angle=th, role=r["role"], reference_eval=r["reference"],
                   lx_A=round(lx, 3), alat=a,
                   n_pred=len(dd), D_pred_A=round(lx / len(dd), 3) if len(dd) else np.nan,
                   D_pred_et_A=round(float(np.std(sp)), 3) if len(sp) else np.nan,
                   n_dxa=len(L), n_dxa_fiables=sum(l["ok"] for l in L),
                   D_dxa_A=round(lx / len(L), 3) if L else np.nan,
                   contenu_pred=round(float(np.linalg.norm(bp.sum(axis=0))) / lx, 4) if len(dd) else 0.0,
                   contenu_dxa=round(float(np.linalg.norm(bd.sum(axis=0))) / lx, 4) if L else np.nan,
                   contenu_frank=round(2 * np.sin(np.radians(tm) / 2), 4), theta_min=round(tm, 2),
                   contenu_ref_proche=round(2 * np.sin(np.radians(dth) / 2), 4),
                   b_pred_sur_a=round(float(np.mean(np.linalg.norm(bp, axis=1))) / a, 4) if len(dd) else np.nan,
                   reference_proche=nom, famille_attendue=" + ".join(f"{k}:{fr:g}" for k, fr in FAM_REF.get(nom, [])), D_reference_proche_A=round(D_ref, 3) if np.isfinite(D_ref) else np.nan,
                   N_reference_proche=round(lx / D_ref, 2) if np.isfinite(D_ref) else 0.0)   # sur la référence exacte : 0 attendu
        row.update({f"pred_{k}": fam[f] for k, f in enumerate(je.FAMILIES)})
        row.update({f"dxa_{k}": famd[f] for k, f in enumerate(je.FAMILIES)})
        out.append(row)
    return out


MK_AX = {"stgb001": "o", "stgb110": "D", "stgb111": "^"}
FAM_BA = [np.sqrt(2) / 6, 1 / 3, 1 / np.sqrt(6), np.sqrt(2) / 3, 1 / np.sqrt(3), 1 / np.sqrt(2), 1.0]   # |b|/a de chaque famille


def _rms_b(rows):
    return float(np.sqrt(np.mean([float(r["bx_A"]) ** 2 + float(r["by_A"]) ** 2 + float(r["bz_A"]) ** 2 for r in rows]))) if rows else np.nan


def fig_espacements(plt):
    """Fig. 7 : une ligne par axe ([001], [110], [111]), quatre colonnes : espacement, contenu de Burgers, familles Cu, familles Al."""
    tab = espacements_table()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "espacements_tous.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tab[0]))
        w.writeheader()
        w.writerows(tab)
    print("  familles : " + " ; ".join(f"{k} = {f}" for k, f in enumerate(je.FAMILIES)))
    for s in ("stgb001", "stgb110", "stgb111"):
        T = [r for r in tab if r["serie"] == s]
        print(f"\n  ==== {SER[s]} : {len(T)} joints ====")
        print("  métal  #   θ(°)    rôle          lx(Å)  N_pr  D_pr(Å)  N_dxa  D_dxa(Å) | Σb/lx pr  dxa   Frank(θmin) réf.proche | réf. la plus proche : N attendu | familles (k:n) réseau | DXA")
        for r in T:
            fp = " ".join(f"{k}:{r[f'pred_{k}']}" for k in range(7) if r[f"pred_{k}"])
            fd = " ".join(f"{k}:{r[f'dxa_{k}']}" for k in range(7) if r[f"dxa_{k}"])
            print(f"  {r['metal']:3s} {r['numero']:3d} {r['angle']:7.2f}  {r['role']:12s} {r['lx_A']:7.2f} {r['n_pred']:4d} {r['D_pred_A']:8.2f} "
                  f"{r['n_dxa']:5d} {r['D_dxa_A']:8.2f}  | {r['contenu_pred']:.3f}  {r['contenu_dxa']:.3f}  {r['contenu_frank']:.3f}       {r['contenu_ref_proche']:.3f}  "
                  f"| {r['reference_proche']} : {r['N_reference_proche']} | réseau {fp or '-'} | DXA {fd or '-'}")
    from matplotlib.lines import Line2D
    fig, AX = plt.subplots(3, 2, figsize=(W_FULL, 8.2), gridspec_kw=dict(hspace=0.38, wspace=0.22, width_ratios=(1, 1.25)))
    lettres = "abcdef"
    fam_h = {}
    print("\n  Courbes de Frank de la colonne de gauche (à reprendre dans la légende LaTeX) :")
    for i, s in enumerate(("stgb001", "stgb110", "stgb111")):
        T = [r for r in tab if r["serie"] == s]
        print(f"    {SER[s]} : " + ", ".join(f"{('solid', 'dashed', 'dash-dot', 'dotted')[k]} = {nom}" for k, (_, _, nom, _) in enumerate(REFS[s])))
        axS, axF = AX[i]
        tmax = AXE_MAX[s]
        th = np.linspace(0.5, tmax - 0.5, 600)
        inv = [r["angle"] for r in T if r["role"] == "nye_invalide"]
        for ax in (axS, axF):
            ax.set_xlim(0, tmax)
            if inv:
                ax.axvspan(min(inv) - 1.5, max(inv) + 1.5, color="0.88", lw=0, zorder=0)
        # gauche : espacement
        ax = axS
        for m in ("Cu", "Al"):
            a = 3.615 if m == "Cu" else 4.05
            for k, (t0, ba, nom, (lo, hi)) in enumerate(REFS[s]):
                D = ba * a / (2 * np.sin(np.radians(np.abs(th - t0)) / 2))
                inside = (th >= lo) & (th <= hi)
                ax.plot(np.where(inside, th, np.nan), D, LS_REF[k % 4], color=C_METAL[m], lw=1.0, alpha=0.8)
                ax.plot(np.where(~inside, th, np.nan), D, LS_REF[k % 4], color=C_METAL[m], lw=0.5, alpha=0.18)
            for r in [r for r in T if r["metal"] == m]:
                out_ = r["role"] == "nye_invalide"
                if r["n_pred"] > 0:
                    ax.plot(r["angle"], r["D_pred_A"], "o", ms=3.6, color=C_METAL[m], mfc="white" if out_ else C_METAL[m],
                            mec=C_METAL[m], mew=0.7, zorder=3)
                else:
                    ax.plot(r["angle"], 60, "v", ms=4, color=C_METAL[m], mfc="white", mew=0.7, clip_on=False, zorder=3)
                if np.isfinite(r["D_dxa_A"]):
                    ax.plot(r["angle"], r["D_dxa_A"], "s", ms=6, mfc="none", mec=C_METAL[m], mew=0.6, zorder=2)
        ax.set_yscale("log")
        dv = [r["D_pred_A"] for r in T if np.isfinite(r["D_pred_A"])] + [r["D_dxa_A"] for r in T if np.isfinite(r["D_dxa_A"])]
        ax.set_ylim(0.8 * min(dv + [2.0]), 60)
        from matplotlib.ticker import FixedLocator, NullFormatter, FormatStrFormatter
        ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50]))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("spacing D = l$_x$/N (Å)")
        ax.text(-0.3, 0.5, SER[s], transform=ax.transAxes, rotation=90, fontsize=10, fontweight="bold", va="center", ha="center")
        # droite : familles en miroir, Cu au-dessus de l'axe, Al au-dessous
        ax = axF
        ang = sorted({r["angle"] for r in T})
        wbar = 0.8 * (min(np.diff(ang)) if len(ang) > 1 else 2.0)
        top = 1.0
        for m, sg in (("Cu", 1), ("Al", -1)):
            t = [r for r in T if r["metal"] == m]
            x = np.array([r["angle"] for r in t])
            bottom = np.zeros(len(t))
            for k in range(7):
                v = np.array([r[f"pred_{k}"] for r in t], float)
                if v.sum():
                    hb = ax.bar(x, sg * v, bottom=sg * bottom, width=wbar, color=FAM_COL[k], lw=0, zorder=2)
                    fam_h.setdefault(k, hb)
                    bottom += v
            nr = np.array([r["N_reference_proche"] for r in t], float)
            for xi, ni, r in zip(x, nr, t):
                b0 = 0.0
                for k, fr in FAM_REF.get(r["reference_proche"], []):
                    ax.bar(xi, sg * ni * fr, bottom=sg * b0, width=wbar * 1.35, fill=False, edgecolor=FAM_COL[k], ls="--", lw=0.8, zorder=3)
                    b0 += ni * fr
            d = [r for r in t if r["reference_eval"] == "dxa"]
            ax.plot([r["angle"] for r in d], [sg * r["n_dxa"] for r in d], "*", ms=5.5, color="black", mew=0.2, zorder=4)
            top = max(top, bottom.max(initial=0), np.nanmax(nr, initial=0), max([r["n_dxa"] for r in d], default=0))
        ax.axhline(0, color="black", lw=0.7, zorder=5)
        lim = 1.12 * top + 0.5
        ax.set_ylim(-lim, lim)
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):g}"))
        ax.text(0.01, 0.97, "Cu", transform=ax.transAxes, fontsize=7, fontweight="bold", color=C_METAL["Cu"], va="top")
        ax.text(0.01, 0.03, "Al", transform=ax.transAxes, fontsize=7, fontweight="bold", color=C_METAL["Al"], va="bottom")
        ax.set_ylabel("dislocations per period")
        ax.grid(axis="x", visible=False)
        for j, ax in enumerate((axS, axF)):
            ax.set_xlabel("misorientation θ (°)")
            letter(ax, lettres[2 * i + j], dx=-0.12, dy=1.02)
    AX[0][0].set_title("Spacing", fontsize=8)
    AX[0][1].set_title("Predicted families (Cu above, Al below)", fontsize=8)
    H = [Line2D([], [], marker="o", ls="", color="0.3", ms=3.5), Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", ms=3.5),
         Line2D([], [], marker="s", ls="", mfc="none", mec="0.3", ms=5.5), Line2D([], [], marker="v", ls="", mfc="white", mec="0.3", ms=4),
         Line2D([], [], color="0.3", lw=1.0), Line2D([], [], marker="s", ls="", color=C_METAL["Cu"], ms=5),
         Line2D([], [], marker="s", ls="", color=C_METAL["Al"], ms=5),
         plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor="0.4", ls="--"), Line2D([], [], marker="*", ls="", color="black", ms=6)]
    L = ["network", "network, outside validity domain", "DXA", "N = 0 (network)", "Frank–Bilby (see caption)", "Cu", "Al",
         "expected number (Frank); colour = expected family", "DXA count"]
    fk = sorted(fam_h)
    H += [fam_h[k] for k in fk]
    L += [FAM_EN[k] for k in fk]
    vide = plt.Line2D([], [], ls="", marker="")
    while len(H) % 4:
        H.append(vide); L.append("")
    fig.legend(H, L, loc="lower center", ncol=len(H) // 4, fontsize=6, bbox_to_anchor=(0.5, -0.045))
    save(fig, "fig7_espacements")
    plt.close(fig)
    print(f"\n  tableau : {os.path.join(OUT, 'espacements_tous.csv')}")
    return tab


def fig_physique(plt, tab):
    """Fig. 8 : (a) D prédit contre D de Frank, (b) |b|/a réseau et DXA, (c) erreur relative sur D, (d) énergie γ et
    ajustements de Read-Shockley, (e) E_d/K contre ln(D/b), réseau et DXA, (f) légende de (e). Trois axes, joints de test."""
    from scipy.optimize import curve_fit
    from matplotlib.lines import Line2D
    import physique as ph
    E = read(os.path.join(REV, "energie_atomes", "energies_joints.csv"))
    # γ publié par Tschopp quand il existe (référence publiée) ; sinon γ recalculé (identique à 2 % près pour 132 joints sur 136)
    gam = {(r["metal"], r["serie"], str(r["numero"])):
           (fnum(r["angle"]), fnum(r.get("gamma_tschopp")) if np.isfinite(fnum(r.get("gamma_tschopp"))) else fnum(r["gamma_calcule"]))
           for r in E}
    print(f"  énergies des joints : valeurs publiées par Tschopp pour {sum(np.isfinite(fnum(r.get('gamma_tschopp'))) for r in E)} joints sur {len(E)}")
    # énergie des références : cristal 0 ; macles Σ3 du jeu [110] ; le Σ3 à 60° autour de [111] est le même joint Σ3{112}
    # que le [110] à 70,53° (le plan {112} contient [111] et [110]) : on prend la même énergie.
    g_s3 = {}
    for (m, s, n), (a, g) in gam.items():
        if s == "stgb110" and abs(a - 70.53) < 0.05:
            g_s3[(m, "Σ3 (70.53°), a/6⟨112⟩")] = g
            g_s3[(m, "Σ3 (60°), a/6⟨112⟩")] = g
        if s == "stgb110" and abs(a - 109.47) < 0.05:
            g_s3[(m, "Σ3 (109.47°), a/3⟨111⟩")] = g
    print("  énergies des références Σ3 (mJ/m²) : " + ", ".join(f"{m} {nom} = {g:.1f}" for (m, nom), g in sorted(g_s3.items())))
    # compléments par joint : |b| moyen prédit et DXA, E_d/K réseau et DXA
    dets = [d for d in read(os.path.join(EVAL, "detections.csv")) if d["methode"] == "reseau" and d["bruit"] == "aucun"]
    by = {}
    for d in dets:
        by.setdefault((d["metal"], d["serie"], str(d["numero"])), []).append(d)
    lab = {}
    for r in je.read_labels():
        if r.get("fiable", "True") == "True":
            lab.setdefault((r["metal"], r["serie"], str(r["numero"])), []).append(r)
    rows = []
    for r in tab:
        key = (r["metal"], r["serie"], str(r["numero"]))
        a = r["alat"]
        mu, nu, _ = ph.iso(r["metal"])
        g = gam.get(key, (np.nan, np.nan))[1]
        nom = r["reference_proche"]
        g_ref = 0.0 if nom.startswith("crystal") else g_s3.get((r["metal"], nom), np.nan)
        bp, bd = _rms_b(by.get(key, [])), _rms_b(lab.get(key, []))
        def ed_k(D, b):
            if not (np.isfinite(D) and np.isfinite(b) and b > 0 and np.isfinite(g - g_ref)):
                return np.nan, np.nan
            K = mu * ph.GPA * b * b / (4 * np.pi * (1 - nu))
            return np.log(D / b), (g - g_ref) / ph.EV_A2 * D / K
        xp, yp = ed_k(r["D_pred_A"], bp)
        xd, yd = ed_k(r["D_dxa_A"], bd)
        fe = FAM_REF.get(nom, [])
        rows.append(dict(r, gamma=g, gamma_ref=g_ref, b_pred_sur_a=bp / a, b_dxa_sur_a=bd / a,
                         b_attendu_sur_a=sum(FAM_BA[k] * fr for k, fr in fe) if fe else np.nan,
                         lnDb_pred=xp, EdK_pred=yp, lnDb_dxa=xd, EdK_dxa=yd,
                         D_ref=r["D_reference_proche_A"],
                         err_D=abs(r["D_pred_A"] - r["D_reference_proche_A"]) / r["D_reference_proche_A"]
                         if np.isfinite(r["D_pred_A"]) and np.isfinite(r["D_reference_proche_A"]) else np.nan))
    with open(os.path.join(OUT, "physique_tous.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    C_AX = {"stgb001": "#0072B2", "stgb110": "#D55E00", "stgb111": "#009E73"}    # une couleur par axe
    MK_M = {"Cu": "o", "Al": "s"}                                                 # une forme par métal
    fig, axs = plt.subplots(2, 3, figsize=(W_FULL, 5.0), gridspec_kw=dict(hspace=0.42, wspace=0.38))
    def pt(ax, x, y, r, dxa=False, ms=3.4):
        if dxa:
            ax.plot(x, y, MK_M[r["metal"]], ms=ms + 2.2, mfc="none", mec=C_AX[r["serie"]], mew=0.8, zorder=2)
        else:
            out_ = r["role"] == "nye_invalide"
            ax.plot(x, y, MK_M[r["metal"]], ms=ms, color=C_AX[r["serie"]], mfc="white" if out_ else C_AX[r["serie"]],
                    mec=C_AX[r["serie"]], mew=0.7, zorder=3)
    # (a) parité des espacements
    ax = axs[0][0]
    n0 = 0
    print("\n  Espacement prédit contre Frank (référence la plus proche) :")
    for s in ("stgb001", "stgb110", "stgb111"):
        for m in ("Cu", "Al"):
            t = [r for r in rows if r["serie"] == s and r["metal"] == m and np.isfinite(r["D_ref"])]
            n0 += sum(r["n_pred"] == 0 for r in t)
            t = [r for r in t if np.isfinite(r["D_pred_A"])]
            for r in t:
                pt(ax, r["D_ref"], r["D_pred_A"], r)
            if len(t) > 2:
                print(f"    {m} {SER[s]} : {len(t)} joints, R²_NS = {nse([r['D_pred_A'] for r in t], [r['D_ref'] for r in t]):.3f}, "
                      f"erreur relative médiane {100 * np.median([r['err_D'] for r in t]):.1f} %")
    print(f"    joints sans détection (N = 0), absents de (a) : {n0}")
    lim = [1.5, 60]
    ax.plot(lim, lim, "-", color="0.5", lw=0.7, zorder=1)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter
    for a_ in (ax.xaxis, ax.yaxis):
        a_.set_major_locator(FixedLocator([2, 5, 10, 20, 50])); a_.set_major_formatter(FormatStrFormatter("%g")); a_.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Frank–Bilby spacing (Å)")
    ax.set_ylabel("predicted spacing (Å)")
    ax.set_title("Spacing", fontsize=8)
    # (b) parité de |b| : réseau contre DXA ; les groupes montrent la famille, dont la transition a⟨100⟩ → ½⟨110⟩ en [001]
    ax = axs[0][1]
    for k in (2, 4, 5, 6):
        ax.axhline(FAM_BA[k], color="0.8", lw=0.5, ls=":", zorder=0); ax.axvline(FAM_BA[k], color="0.8", lw=0.5, ls=":", zorder=0)
    for k, lab_ in ((6, "a⟨100⟩"), (5, "½⟨110⟩"), (4, "⅓⟨111⟩"), (2, "⅙⟨112⟩")):
        ax.text(FAM_BA[k] + 0.01, 0.22, lab_, fontsize=4.8, color="0.45", rotation=90, va="bottom")
    nb = 0
    for r in rows:
        if np.isfinite(r["b_dxa_sur_a"]) and np.isfinite(r["b_pred_sur_a"]):
            pt(ax, r["b_dxa_sur_a"], r["b_pred_sur_a"], r)
            nb += 1
    ax.plot([0.2, 1.15], [0.2, 1.15], "-", color="0.5", lw=0.7, zorder=1)
    ax.set_xlim(0.2, 1.15); ax.set_ylim(0.2, 1.15)
    ax.set_xlabel("r.m.s. |b| / a, DXA")
    ax.set_ylabel("r.m.s. |b| / a, network")
    ax.set_title("Burgers vector", fontsize=8)
    print(f"\n  |b| réseau contre DXA : {nb} joints avec étiquettes DXA fiables")
    # (c) contenu de Burgers total : prédit (plein) et DXA (ouvert) contre Frank, référence la plus proche
    ax = axs[0][2]
    for r in rows:
        x = r["contenu_ref_proche"]
        pt(ax, x, r["contenu_pred"], r)
        if np.isfinite(r["contenu_dxa"]):
            pt(ax, x, r["contenu_dxa"], r, dxa=True)
    ax.plot([0, 1.0], [0, 1.0], "-", color="0.5", lw=0.7, zorder=1)
    ax.set_xlim(-0.02, 0.8); ax.set_ylim(-0.02, 1.0)
    ax.set_xlabel("Frank: 2 sin(|θ − θ$_0$|/2)")
    ax.set_ylabel("|Σ b| / l$_x$")
    ax.set_title("Net Burgers content", fontsize=8)
    # (d) accord Cu–Al : même géométrie de joint (même axe, même numéro, même angle) dans les deux métaux
    ax = axs[1][0]
    rng_ = np.random.default_rng(7)                               # léger décalage des points (nombres entiers superposés)
    byk = {(r["metal"], r["serie"], r["numero"]): r for r in rows}
    paires = [(byk[("Cu", s, n)], byk[("Al", s, n)]) for (m, s, n) in byk
              if m == "Cu" and ("Al", s, n) in byk and abs(byk[("Cu", s, n)]["angle"] - byk[("Al", s, n)]["angle"]) < 0.01]
    maj = lambda r, pre: int(np.argmax([r[f"{pre}_{k}"] for k in range(7)])) if sum(r[f"{pre}_{k}"] for k in range(7)) else -1
    nmax = 1
    for c, a_ in paires:
        out_ = "nye_invalide" in (c["role"], a_["role"])
        j1, j2 = rng_.uniform(-0.25, 0.25, 2)
        ax.plot(a_["n_pred"] + j1, c["n_pred"] + j2, "o", ms=3.4, color=C_AX[c["serie"]],
                mfc="white" if out_ else C_AX[c["serie"]], mec=C_AX[c["serie"]], mew=0.7, zorder=3)
        if c["reference_eval"] == "dxa" and a_["reference_eval"] == "dxa":
            ax.plot(a_["n_dxa"] + j1, c["n_dxa"] + j2, "s", ms=5.6, mfc="none", mec=C_AX[c["serie"]], mew=0.8, zorder=2)
        nmax = max(nmax, c["n_pred"], a_["n_pred"], c["n_dxa"], a_["n_dxa"])
    ax.plot([0, nmax + 1], [0, nmax + 1], "-", color="0.5", lw=0.7, zorder=1)
    ax.set_xlim(-0.8, nmax + 1); ax.set_ylim(-0.8, nmax + 1)
    ax.set_xlabel("dislocations per period, Al")
    ax.set_ylabel("dislocations per period, Cu")
    ax.set_title("Cu–Al consistency", fontsize=8)
    print("\n  Accord Cu–Al (même géométrie de joint, gabarits exclus) :")
    for s_ in ("stgb001", "stgb110", "stgb111", "tous"):
        pp = [(c, a_) for c, a_ in paires if s_ == "tous" or c["serie"] == s_]
        pd_ = [(c, a_) for c, a_ in pp if c["reference_eval"] == "dxa" and a_["reference_eval"] == "dxa"]
        if not pp:
            continue
        txt = (f"    {SER.get(s_, 'tous les axes'):14s} réseau : {len(pp):3d} paires, même nombre {100 * np.mean([c['n_pred'] == a_['n_pred'] for c, a_ in pp]):5.1f} %, "
               f"même famille majoritaire {100 * np.mean([maj(c, 'pred') == maj(a_, 'pred') for c, a_ in pp]):5.1f} %")
        if pd_:
            txt += (f" | DXA : {len(pd_):3d} paires, même nombre {100 * np.mean([c['n_dxa'] == a_['n_dxa'] for c, a_ in pd_]):5.1f} %, "
                    f"même famille majoritaire {100 * np.mean([maj(c, 'dxa') == maj(a_, 'dxa') for c, a_ in pd_]):5.1f} %")
        print(txt)
    # Read-Shockley sur les énergies atomistiques : imprimé seulement (une phrase dans les Méthodes)
    print("\n  Read-Shockley sur les énergies atomistiques (au moins 3 points à faible angle d'une référence cristal) :")
    for metal, s, name, ba, tmax_, pts in ph.low_angle_sets(E):
        t, g = np.array(pts).T
        try:
            (g0, A), _ = curve_fit(ph.rs, t, g, p0=(g.max() / t.max(), 1.0), maxfev=20000)
        except RuntimeError:
            continue
        print(f"    {metal} {SER[s]} branche {name} : {len(t)} points, γ0 = {g0:.1f} mJ/m², A = {A:.3f}")
    # (e) E_d/K : réseau (plein) et DXA (ouvert) ; points hors cadre ramenés au bord (flèche)
    ax = axs[1][1]
    leg = []
    vals = [r["EdK_pred"] for r in rows if np.isfinite(r["EdK_pred"]) and r["lnDb_pred"] >= np.log(1.5)]
    lo_, hi_ = (np.percentile(vals, 3), np.percentile(vals, 97)) if vals else (0, 1)
    pad = 0.15 * (hi_ - lo_)
    ylo, yhi = lo_ - pad, hi_ + pad
    def ptc(x, y, r, dxa=False):
        if y > yhi or y < ylo:
            ax.plot(x, yhi if y > yhi else ylo, "^" if y > yhi else "v", ms=4, color=C_AX[r["serie"]], clip_on=False, zorder=4)
        else:
            pt(ax, x, y, r, dxa=dxa, ms=3)
    print("\n  E_d / K contre ln(D/b) (D/b ≥ 1,5 ; référence la plus proche) :")
    for s in ("stgb001", "stgb110", "stgb111"):
        for m in ("Cu", "Al"):
            t = [r for r in rows if r["serie"] == s and r["metal"] == m]
            dd = [r for r in t if np.isfinite(r["EdK_dxa"]) and r["lnDb_dxa"] >= np.log(1.5)]
            for r in dd:
                ptc(r["lnDb_dxa"], r["EdK_dxa"], r, dxa=True)
            tp = [r for r in t if np.isfinite(r["EdK_pred"]) and r["lnDb_pred"] >= np.log(1.5)]
            for r in tp:
                ptc(r["lnDb_pred"], r["EdK_pred"], r)
            if len(tp) >= 4:
                # [001] : la droite exclut les joints où le réseau trouve moins de la moitié du nombre de Frank-Bilby
                # (échec du réseau) ; la pente avec tous les joints est donnée aussi (légende et journal)
                p_tous = np.polyfit([r["lnDb_pred"] for r in tp], [r["EdK_pred"] for r in tp], 1)[0]
                rate = [r for r in tp if s == "stgb001" and r["n_pred"] < 0.5 * r["N_reference_proche"]]
                tf = [r for r in tp if r not in rate]
                x = np.array([r["lnDb_pred"] for r in tf]); y = np.array([r["EdK_pred"] for r in tf])
                p, c = np.polyfit(x, y, 1)
                xx = np.linspace(x.min(), x.max(), 20)
                ls = "-" if m == "Cu" else "--"
                ax.plot(xx, p * xx + c, ls, color=C_AX[s], lw=1.0)
                pd_ = np.polyfit([r["lnDb_dxa"] for r in dd], [r["EdK_dxa"] for r in dd], 1)[0] if len(dd) >= 4 else np.nan
                leg.append((Line2D([], [], color=C_AX[s], ls=ls, lw=1.0),
                            f"{m} {SER[s]}: slope {p:.2f}" + (f" (DXA {pd_:.2f})" if np.isfinite(pd_) else "")
                            + (f"\n   ({len(rate)} failed GBs excluded; all: {p_tous:.1f})" if rate else "")))
                print(f"    {m} {SER[s]} : réseau pente {p:.2f} (n = {len(tf)}"
                      + (f", sans {len(rate)} joints ratés ; tous les joints : {p_tous:.2f}, n = {len(tp)}" if rate else "") + ") ; DXA pente "
                      + (f"{pd_:.2f} (n = {len(dd)})" if np.isfinite(pd_) else f"non ajustée (n = {len(dd)})"))
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel("ln(D / b)")
    ax.set_ylabel("E$_d$ / K")
    ax.set_title("Energy per dislocation", fontsize=8)
    # (f) légende
    ax = axs[1][2]
    ax.axis("off")
    H = [Line2D([], [], marker="o", ls="", color=C_AX[s], ms=5) for s in ("stgb001", "stgb110", "stgb111")]
    L = ["[001]", "[110]", "[111]"]
    H += [Line2D([], [], marker="o", ls="", color="0.35", ms=4), Line2D([], [], marker="s", ls="", color="0.35", ms=4),
          Line2D([], [], marker="o", ls="", mfc="white", mec="0.35", ms=4), Line2D([], [], marker="o", ls="", mfc="none", mec="0.35", ms=6, mew=0.8),
          Line2D([], [], marker="^", ls="", color="0.35", ms=4)]
    L += ["Cu", "Al", "outside validity domain", "DXA (open, large)", "beyond the frame"]
    H += [Line2D([], [], marker="o", ls="", color="0.35", ms=4), Line2D([], [], marker="s", ls="", mfc="none", mec="0.35", ms=5.5, mew=0.8)]
    L += ["(d): network, one point per boundary geometry", "(d): DXA"]
    H += [h for h, _ in leg]
    L += [l for _, l in leg]
    ax.legend(H, L, loc="center", fontsize=5.6, ncol=1, frameon=False, title="all panels; lines: fits of the network points in (e)", title_fontsize=5.6)
    for k, ax in enumerate(list(axs.flat)[:5]):
        letter(ax, "abcde"[k], dx=-0.3, dy=1.1)
    save(fig, "fig8_physique")
    plt.close(fig)
    print(f"  tableau : {os.path.join(OUT, 'physique_tous.csv')}")


# ============================================================
# Fig. 9 : image expérimentale (HAADF-STEM, Al [111])
EXP_JOINTS = [("sigma13b", r"Al $\Sigma13b$ [111]")]
EXP_A = 4.05            # Å, Al
EXP_THETA = {"sigma13b": "26.8 ± 0.5°"}      # désorientation publiée par les auteurs de l'image (Saood et al. 2024, tableau 1)
EXP_DONNEES = os.path.join(os.path.dirname(REV), "donnees_stem_al111")
EXP_IMAGES = {          # image et binning utilisés par nye_image.py pour écrire nye_image/<joint>/colonnes.csv
    "sigma13b": dict(fichier="1616 15.5 Mx HAADF_Sigma 13b_Symmetric_variant_I_Figure 2(b).emd", binning=1),
}
EXP_ZONE = {}           # zone x0,x1,y0,y1 (Å) si --zone a été utilisée avec nye_image.py, ex. {"sigma13b": (0, 60, 0, 60)}


def exp_resultats(nom):
    """Recalcule, à partir des colonnes, la carte de Nye et les détections, exactement comme nye_image.py."""
    import nye_image as ni
    xy = ni.colonnes_depuis_csv(os.path.join(REV, "nye_image", nom, "colonnes.csv"))
    if nom in EXP_ZONE:
        x0, x1, y0, y1 = EXP_ZONE[nom]
        xy = xy[(xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)]
    modele = os.path.join(REV, "modeles", "unet_c3_g0.pt")
    res = ni.analyse(xy, EXP_A, modele=modele if os.path.exists(modele) else None)
    res["xy0"] = xy                       # colonnes dans le repère de l'image (Å), même ordre que res["xy"]
    return res


def exp_image(nom, res):
    """Image HAADF (signal DCFI si présent, comme nye_image.py) ré-échantillonnée dans le repère redressé de la carte :
    la rotation et la translation sont ajustées (Procrustes) entre les colonnes de l'image et les colonnes redressées."""
    import nye_image as ni
    from scipy.ndimage import map_coordinates
    info = EXP_IMAGES.get(nom)
    chemin = os.path.join(EXP_DONNEES, info["fichier"]) if info else ""
    if not os.path.exists(chemin):
        print(f"     image absente ({chemin}) : panneau de gauche sans image")
        return None
    im, ax, b = ni.image_moyenne(chemin, "auto", info["binning"], None, True)
    unite = str(ax.units).strip().lower()
    p = ax.scale * b * {"nm": 10.0, "å": 1.0, "a": 1.0, "pm": 0.01}[unite]
    A, B = res["xy0"], res["xy"]
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((B - cb).T @ (A - ca))
    R = U @ Vt                                            # B - cb = R (A - ca)
    print(f"     image {im.shape}, pixel {p:.4f} Å ; écart du recalage colonnes -> repère redressé : "
          f"{np.sqrt(np.mean(np.sum(((A - ca) @ R.T - (B - cb)) ** 2, 1))):.3f} Å")
    return im, p, R, ca, cb


def fig9_experimental(plt):
    """Une colonne par joint : (a) image HAADF, puis la même carte de Nye trois fois, avec (b) le réseau, (c) B1 et
    B1 + intégrale, (d) B2. Une méthode par carte : les marqueurs ne se recouvrent pas. Marqueurs des méthodes simples
    en blanc cerné de noir, comme les références dans la Fig. 3 ; réseau aux couleurs des familles."""
    import matplotlib.patheffects as pe
    from matplotlib.lines import Line2D
    from scipy.ndimage import map_coordinates
    PIX = 0.5
    HY = 9.0
    R_ = [exp_resultats(nom) for nom, _ in EXP_JOINTS]
    n = len(EXP_JOINTS)
    fig = plt.figure(figsize=(W_FULL, 6.4))
    gs = fig.add_gridspec(4, n, hspace=0.42, wspace=0.22, left=0.09, right=0.86, top=0.95, bottom=0.2)
    contour = [pe.withStroke(linewidth=2.6, foreground="black")]
    im_map, ax_maps = None, []
    for c, ((nom, titre), res) in enumerate(zip(EXP_JOINTS, R_)):
        print(f"  {nom} ...", flush=True)
        M, gx, gy, yg = res["M"], res["gx"], res["gy"], res["y_gb"]
        ratio = res["frank_mesure"] / res["frank_attendu"]
        # (a) image HAADF dans le repère de la carte
        ax = fig.add_subplot(gs[0, c])
        img = exp_image(nom, res)
        if img is not None:
            im, p, Rm, ca, cb = img
            X, Y = np.meshgrid(np.arange(gx[0], gx[-1], 0.1), np.arange(yg - HY, yg + HY, 0.1))
            P = (np.stack([X.ravel(), Y.ravel()], 1) - cb) @ Rm + ca          # repère redressé -> image (Å)
            I = map_coordinates(im, [P[:, 1] / p, P[:, 0] / p], order=1, mode="nearest").reshape(X.shape)
            lo, hi = np.percentile(I, [1, 99.5])
            ax.imshow(I, origin="lower", cmap="gray", vmin=lo, vmax=hi, extent=[gx[0], gx[-1], -HY, HY],
                      interpolation="bilinear")
        else:
            xy = res["xy"]
            ax.plot(xy[:, 0], xy[:, 1] - yg, ".", ms=2, color="0.2", mew=0)
        ax.set_title(f"{titre}: HAADF-STEM image (θ = {EXP_THETA[nom]})",
                     fontsize=7.5, loc="left")
        letter(ax, "a", dx=-0.1)
        axes = [ax]
        A = np.hypot(M[2], M[5])
        A = A / np.percentile(A, 99.7)
        sel = np.abs(gy - yg) <= 6.0
        taches = []
        for x in np.atleast_1d(res.get("taches_x", [])):
            if gx[0] + 5 <= x <= gx[-1] - 5:
                i = int(round((x - gx[0]) / PIX))
                taches.append((x, gy[sel][int(np.argmax(A[i, sel]))] - yg))
        smp = res.get("simples", {})
        b1 = smp.get("B1", np.zeros((0, 2)))
        b2 = smp.get("B2", np.zeros((0, 2)))
        b1b = smp.get("B1_b", np.zeros((0, 2)))
        dets = res.get("detections", [])
        titres = [f"Nye map from (a), network: {len(dets)} detections",
                  f"Same map, B1: {len(b1)} detections; arrows: B1 + integral",
                  f"Same map, B2: {len(b2)} detections"]
        for k in range(3):
            ax = fig.add_subplot(gs[k + 1, c])
            im_map = ax.imshow(A.T, origin="lower", extent=[gx[0], gx[-1], gy[0] - yg, gy[-1] - yg], cmap="jet",
                               vmin=0, vmax=1, interpolation="nearest")
            for x, y in taches:                                      # référence : dislocations de la carte
                circ = plt.Circle((x, y), 2.5, fill=False, lw=1.4, ec="#ff00ff", ls="--", zorder=3)
                circ.set_path_effects([pe.withStroke(linewidth=2.4, foreground="black")])
                ax.add_patch(circ)
            if k == 0:
                for q in dets:
                    x, y = gx[0] + q[0] * PIX, gy[0] + q[1] * PIX - yg
                    f = q[2]
                    bx, by = float(q[4][0]), float(q[4][1])
                    if np.hypot(bx, by) > 0.3:
                        a_ = ax.annotate("", xy=(x + 1.5 * bx, y + 1.5 * by), xytext=(x, y), zorder=5,
                                         arrowprops=dict(arrowstyle="-|>", color="white", lw=1.1, mutation_scale=7))
                        a_.arrow_patch.set_path_effects(contour)
                    ln, = ax.plot(x, y, FAM_MK[f], ms=6.5, color=FAM_COL[f], mec="black", mew=0.7, zorder=6)
                    ln.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])
            elif k == 1:
                for (x, y), bb in zip(b1, b1b):
                    if np.hypot(*bb) > 0.3:
                        a_ = ax.annotate("", xy=(x + 1.5 * bb[0], y - yg + 1.5 * bb[1]), xytext=(x, y - yg), zorder=4,
                                         arrowprops=dict(arrowstyle="-|>", color="white", lw=1.1, mutation_scale=7))
                        a_.arrow_patch.set_path_effects(contour)
                if len(b1):
                    ln, = ax.plot(b1[:, 0], b1[:, 1] - yg, "+", ms=8, mew=2.0, color="white", zorder=5)
                    ln.set_path_effects(contour)
            else:
                if len(b2):
                    ln, = ax.plot(b2[:, 0], b2[:, 1] - yg, "x", ms=7, mew=2.0, color="white", zorder=5)
                    ln.set_path_effects(contour)
            ax.set_title(titres[k], fontsize=7.5, loc="left")
            letter(ax, "bcd"[k], dx=-0.1)
            axes.append(ax)
            ax_maps.append(ax)
        for ax in axes:
            ax.set_xlim(gx[0], gx[-1])
            ax.set_ylim(-HY, HY)
            ax.set_aspect("equal")
            ax.grid(False)
            ax.set_ylabel("y (Å)")
        axes[-1].set_xlabel("x along the boundary (Å)")
        print(f"     theta {res['theta']:.2f}°, Frank {ratio:.3f}, {len(dets)} détections du réseau, "
              f"{len(b1)} B1, {len(b2)} B2, {len(taches)} dislocations de la carte (hors bords)", flush=True)
    for ax in ax_maps:
        ax.apply_aspect()
    p1, p3 = ax_maps[-1].get_position(), ax_maps[0].get_position()   # barre de couleur le long des trois cartes
    cax = fig.add_axes([p1.x1 + 0.015, p1.y0, 0.012, p3.y1 - p1.y0])
    cb_ = fig.colorbar(im_map, cax=cax, orientation="vertical")
    cb_.set_label("‖α$_{i3}$‖ / 99.7th percentile", fontsize=6.5)
    cb_.ax.tick_params(labelsize=6)
    from matplotlib.patches import Circle
    from matplotlib.legend_handler import HandlerPatch

    class CercleTirets(HandlerPatch):                     # même cercle en pointillé que sur les cartes
        def create_artists(self, legend, orig, x0, y0, width, height, fontsize, trans):
            c_ = Circle((x0 + width / 2, y0 + height / 2), 0.95 * height, fill=False,
                        ec="#ff00ff", ls=(0, (2.2, 1.6)), lw=1.4, transform=trans)
            c_.set_path_effects([pe.withStroke(linewidth=2.4, foreground="black")])
            return [c_]

    cercle = Circle((0, 0), 1, label="dislocation of the measured map")
    h = [cercle,
         Line2D([], [], marker="+", ls="", color="white", mew=2.0, ms=8, label="B1"),
         Line2D([], [], marker="x", ls="", color="white", mew=2.0, ms=7, label="B2"),
         Line2D([0, 1], [0, 0], color="white", lw=1.1, label="Burgers vector (×1.5)")]
    for x in h[1:]:
        x.set_path_effects(contour)
    h += [Line2D([], [], marker=mk, ls="", color=c_, mec="black", mew=0.7, ms=6, label=f"network: {f_}")
          for c_, mk, f_ in zip(FAM_COL, FAM_MK, FAM_EN)]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.115), ncol=3, fontsize=6.3,
               handler_map={Circle: CercleTirets()})
    save(fig, "fig9_experimental")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seulement", type=int, choices=(2, 3, 4, 5, 6))
    ap.add_argument("--exemples", nargs="+", default=DEFAULT_EXAMPLES)
    ap.add_argument("--carte", choices=list(MAP_CMAP), default="jet",
                    help="palette des cartes des informations supplémentaires : jet (défaut), gris ou magma ; la Fig. 3 est toujours faite en jet ET en gris")
    ap.add_argument("--annexes", action="store_true", help="écrit les tableaux LaTeX des informations supplémentaires")
    ap.add_argument("--supp", action="store_true", help="ajoute les figures supplémentaires : une carte par joint et les tuiles")
    ap.add_argument("--exemple-energie", default=None, help="joint du panneau 6c (défaut : Cu [111] le plus proche de 27,8°)")
    ap.add_argument("--experimental", action="store_true",
                    help="seulement la figure des images expérimentales HAADF-STEM (fig9_experimental)")
    ap.add_argument("--espacements", action="store_true",
                    help="seulement les trois figures d'espacement sur toute la plage angulaire ([001], [110], [111]) et leur tableau")
    a = ap.parse_args()
    global CARTE
    CARTE = a.carte
    plt = setup()
    os.makedirs(OUT, exist_ok=True)
    if a.experimental:
        print("Fig. 9 (images expérimentales) ...", flush=True)
        fig9_experimental(plt)
        return
    if a.espacements:
        print("Fig. 7 (espacements) et Fig. 8 (physique), toute la plage angulaire ...", flush=True)
        fig_physique(plt, fig_espacements(plt))
        return
    ex = a.exemple_energie
    if ex is None:
        try:
            S = read(os.path.join(EVAL, "grands_angles", "synthese.csv"))
            c = [r for r in S if r["metal"] == "Cu" and r["serie"] == "stgb111"]
            r = min(c, key=lambda r: abs(float(r["angle"]) - 27.8))
            ex = f"Cu_stgb111_{r['numero']}"
        except Exception:
            ex = "Cu_stgb111_3"
    jobs = {2: lambda: fig2(plt, a.exemples), 3: lambda: fig3(plt), 4: lambda: (fig4(plt), fig4(plt, ("", "stgb110", "stgb111"), "figS_robustesse_par_axe")),
            5: lambda: fig_physique(plt, fig_espacements(plt)), 6: lambda: fig6(plt, ex)}
    for k, f in jobs.items():
        if a.seulement and k != a.seulement:
            continue
        print(f"Figure {k} ...", flush=True)
        try:
            f()
        except FileNotFoundError as e:
            print(f"  SAUTÉE : fichier absent {e}")
        except Exception:
            print("  ÉCHEC :")
            traceback.print_exc()
    if a.annexes:
        print("Informations supplémentaires (tableaux LaTeX) ...", flush=True)
        annexes()
    if a.supp:
        for name, f in (("cartes de tous les joints", lambda: supp_joints(plt)), ("tuiles d'entraînement", lambda: supp_tiles(plt))):
            print(f"Supplément : {name} ...", flush=True)
            try:
                f()
            except Exception:
                traceback.print_exc()
    if not a.seulement:
        try:
            table1()
        except Exception:
            traceback.print_exc()
    print(f"Terminé. Figures dans {OUT}")


if __name__ == "__main__":
    main()
