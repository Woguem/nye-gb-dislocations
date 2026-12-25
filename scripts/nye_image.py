"""
Tenseur de Nye à partir d'une image à résolution atomique (HAADF-STEM), puis détection par le réseau.

Même principe que nye_tschopp.py, mais en 2D, à partir des colonnes atomiques vues le long de l'axe de flexion :
  1. positions des colonnes (atomap sur une image, ou fichier CSV x,y en Å) ;
  2. orientation de chaque colonne, deux grains, orientation de référence = médiane des deux grains ;
  3. tenseur de correspondance G (2x2) de chaque colonne par moindres carrés sur ses voisines :
     r0_i = G_li r_l  (r : vecteur voisin observé, r0 : vecteur du réseau de référence) ;
  4. G interpolé sur une grille de 0,5 Å, puis  alpha_i3 = -(d_x G_yi - d_y G_xi),  i = x, y.
     alpha_33 (partie vis) est invisible sur une image projetée : il vaut 0. Pour un joint de flexion [111]
     à faible angle, les dislocations 1/2<110> perpendiculaires à [111] sont purement coin, donc alpha_33 = 0.
  5. contrôle de Frank : |somme b| / L = |integrale de alpha_i3| / L comparé à 2 sin(theta/2) ;
  6. (si --modele) prédiction avec le réseau « alpha_i3 seul » (unet_c3_g0.pt).

Réseau de colonnes vu le long de [111] (FCC) : triangulaire, pas d = a / sqrt(6) (Al : 1,65 Å).
Attention : ce réseau projeté a une symétrie d'ordre 6. Une désorientation theta et theta - 60° sont donc
indiscernables sur l'image ; au-dessus de 30°, la carte décrit le joint par rapport au Sigma3 (60°), comme notre
référence Frank-Bilby pour [111].

Usage (depuis revision_article1/) :
  python3 -u nye_image.py --test                                  # contrôle sur un bicristal synthétique
  python3 -u nye_image.py --image fichier.emd --a 4.05 --sortie nye_image/joint1 [--modele modeles/unet_c3_g0.pt]
  python3 -u nye_image.py --colonnes colonnes.csv --a 4.05 --sortie nye_image/joint1   # CSV : x,y en Å
Dépendances pour --image : hyperspy (ou rosettasciio) et atomap. Pour --modele : torch et les scripts du projet.
"""
import argparse
import csv
import os

import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

PIX = 0.5        # Å, comme les cartes d'entraînement


# ------------------------------------------------------------------ colonnes
def decalage_borne(ref, im, maxd):
    """Décalage (d0, d1) à appliquer à im (scipy.ndimage.shift) pour la superposer à ref, cherché à |d| <= maxd px.
    1) corrélation croisée, maximum entier dans la fenêtre ; 2) affinage sous-pixel par moindres carrés."""
    from scipy.ndimage import shift as decale
    from scipy.optimize import minimize
    a = ref - ref.mean()
    b = im - im.mean()
    C = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b)))))
    c0 = np.array(C.shape) // 2
    r = max(1, int(np.floor(maxd)))
    sub = C[c0[0] - r:c0[0] + r + 1, c0[1] - r:c0[1] + r + 1]
    i, j = np.unravel_index(np.argmax(sub), sub.shape)
    d0 = np.array([i - r, j - r], float)
    n0, n1 = ref.shape
    m = r + 2
    zone = (slice(m, n0 - m), slice(m, n1 - m))
    cout = lambda d: np.mean((decale(im, d, order=3, mode="nearest")[zone] - ref[zone]) ** 2)
    res = minimize(cout, d0, method="Nelder-Mead", options=dict(xatol=0.01, fatol=1e-10, maxiter=200))
    d = res.x if np.hypot(*(res.x - d0)) < 1.0 else d0
    return d


def image_moyenne(chemin, signal="auto", binning=1, pas_colonnes_px=None, recaler=True):
    """Lit le fichier, garde le signal demandé, recale les images de la pile (corrélation de phase) et les moyenne."""
    import hyperspy.api as hs
    from scipy.ndimage import shift as decale
    s = hs.load(chemin)
    if isinstance(s, list):
        noms = [str(x.metadata.General.title) for x in s]
        if signal == "auto":
            # DCFI = « drift-corrected frame integration » : pile déjà corrigée de la dérive par Velox
            signal = "DCFI" if "DCFI" in noms else "HAADF"
            if signal == "DCFI":
                recaler = False
            print(f"signal utilisé : {signal}" + (" (déjà corrigé de la dérive, pas de recalage)" if signal == "DCFI" else ""))
        if signal not in noms:
            raise SystemExit(f"signal {signal!r} absent ; signaux disponibles : {noms}")
        s = s[noms.index(signal)]
    pile = np.asarray(s.data, dtype=float)
    if pile.ndim == 2:
        pile = pile[None]
    if not recaler or len(pile) == 1:
        im = pile.mean(axis=0)
        print(f"{len(pile)} image(s) moyennée(s) sans recalage")
        if binning > 1:
            n0, n1 = (np.array(im.shape) // binning) * binning
            im = im[:n0, :n1].reshape(n0 // binning, binning, n1 // binning, binning).mean(axis=(1, 3))
        return im, s.axes_manager.signal_axes[0], binning
    # Recalage pas à pas : chaque image sur la précédente (la dérive entre deux images est petite).
    # Un réseau cristallin est périodique : un décalage d'une période donne aussi un pic de corrélation.
    # On cherche donc le décalage seulement à moins d'une demi-période des colonnes.
    MAX_PAS = 0.45 * pas_colonnes_px if pas_colonnes_px else 3.0
    n0, n1 = pile.shape[1:]
    w = np.outer(np.hanning(n0), np.hanning(n1))
    cum, gardes, total = np.zeros(2), [0], [np.zeros(2)]
    prec = pile[0]
    for k in range(1, len(pile)):
        d = decalage_borne(prec * w, pile[k] * w, MAX_PAS)
        if np.hypot(*d) > 1.5 * MAX_PAS:
            print(f"   image {k} rejetée (pas de {np.hypot(*d):.1f} px)")
            continue
        cum = cum + d
        gardes.append(k)
        total.append(cum.copy())
        prec = pile[k]
    total = np.array(total)
    total -= np.median(total, axis=0)
    alignees = [decale(pile[k], t, order=1, mode="nearest") for k, t in zip(gardes, total)]
    print(f"{len(gardes)} image(s) sur {len(pile)} recalée(s) et moyennée(s) ; dérive max {np.abs(total).max():.2f} px")
    im = np.mean(alignees, axis=0)
    m = int(np.ceil(np.abs(total).max())) + 1                # bords non couverts par toutes les images
    if len(gardes) > 1 and 2 * m < min(im.shape) // 2:
        im = im[m:-m, m:-m]
    if binning > 1:
        n0, n1 = (np.array(im.shape) // binning) * binning
        im = im[:n0, :n1].reshape(n0 // binning, binning, n1 // binning, binning).mean(axis=(1, 3))
    ax = s.axes_manager.signal_axes[0]
    return im, ax, binning


def colonnes_depuis_image(chemin, a, pixel=None, signal="auto", binning=1, recaler=True, separation=None, sortie=None):
    import atomap.api as am
    import hyperspy.api as hs
    s0 = hs.load(chemin)
    s0 = s0[0] if isinstance(s0, list) else s0
    a0 = s0.axes_manager.signal_axes[0]
    p0 = pixel if pixel else a0.scale * {"nm": 10.0, "å": 1.0, "a": 1.0, "pm": 0.01}.get(str(a0.units).strip().lower(), np.nan)
    im, ax, binning = image_moyenne(chemin, signal, binning, pas_colonnes_px=(a / np.sqrt(6)) / p0 if np.isfinite(p0) else None,
                                    recaler=recaler)
    s = hs.signals.Signal2D(im)
    unite = str(ax.units).strip().lower()
    p = pixel if pixel else ax.scale * binning * {"nm": 10.0, "å": 1.0, "a": 1.0, "pm": 0.01}.get(unite, np.nan)
    if not np.isfinite(p):
        raise SystemExit(f"unité de pixel inconnue ({ax.units}) : donne --pixel en Å")
    print(f"image {s.data.shape}, pixel {p:.4f} Å")
    d = a / np.sqrt(6)
    sep = separation if separation else max(2, int(0.75 * d / p))
    print(f"séparation minimale entre colonnes pour atomap : {sep} px (colonnes attendues tous les {d / p:.1f} px)")
    pos = am.get_atom_positions(s, separation=sep, pca=True, subtract_background=True, normalize_intensity=True)
    sub = am.Sublattice(pos, image=s.data)
    sub.find_nearest_neighbors()
    sub.refine_atom_positions_using_center_of_mass()
    sub.refine_atom_positions_using_2d_gaussian()
    xy = np.column_stack([sub.x_position, sub.y_position]) * p
    # doublons : deux pics à moins de 0,6 d sont la même colonne -> on garde leur milieu
    paires = cKDTree(xy).query_pairs(0.6 * d)
    if paires:
        out = set()
        for i, j in paires:
            if i in out or j in out:
                continue
            xy[i] = 0.5 * (xy[i] + xy[j])
            out.add(j)
        xy = np.delete(xy, sorted(out), axis=0)
        print(f"{len(out)} doublon(s) fusionné(s)")
    attendu = im.shape[0] * im.shape[1] * p * p / (np.sqrt(3) / 2 * d * d)
    dnn = cKDTree(xy).query(xy, k=2)[0][:, 1]
    print(f"{len(xy)} colonnes trouvées, pour environ {attendu:.0f} attendues ; distance au plus proche voisin : "
          f"médiane {np.median(dnn):.2f} Å (attendu {d:.2f} Å), 10-90 % : {np.percentile(dnn, 10):.2f}-{np.percentile(dnn, 90):.2f} Å")
    if sortie:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(sortie, exist_ok=True)
        fig, axs = plt.subplots(1, 3, figsize=(16, 5.4))
        ext = [0, im.shape[1] * p, im.shape[0] * p, 0]
        axs[0].imshow(im, cmap="gray", extent=ext)
        axs[0].set_title("image moyennée")
        axs[1].imshow(im, cmap="gray", extent=ext)
        axs[1].plot(xy[:, 0], xy[:, 1], "r.", ms=3)
        axs[1].set_title(f"{len(xy)} colonnes trouvées (~{attendu:.0f} attendues)")
        axs[2].hist(dnn, bins=60, range=(0, 3 * d))
        axs[2].axvline(d, color="r", ls="--", label=f"attendu {d:.2f} Å")
        axs[2].set_xlabel("distance au plus proche voisin (Å)")
        axs[2].legend()
        for a_ in axs[:2]:
            a_.set_xlabel("x (Å)")
        fig.tight_layout()
        fig.savefig(os.path.join(sortie, "image_colonnes.png"), dpi=150)
        plt.close(fig)
        print("écrit :", os.path.join(sortie, "image_colonnes.png"))
    return xy, im, p


def colonnes_depuis_csv(chemin):
    R = list(csv.DictReader(open(chemin)))
    return np.array([[float(r["x"]), float(r["y"])] for r in R])


# ------------------------------------------------------------------ orientation et G
def voisins(xy, d):
    t = cKDTree(xy)
    _, idx = t.query(xy, k=7, distance_upper_bound=1.3 * d)
    return idx[:, 1:]


def angle_local(xy, idx, d):
    """Orientation (mod 60°) de chaque colonne, moyenne circulaire de ses liaisons."""
    n = len(xy)
    ang = np.full(n, np.nan)
    for i in range(n):
        j = idx[i][idx[i] < n]
        if len(j) < 4:
            continue
        v = xy[j] - xy[i]
        phi = np.arctan2(v[:, 1], v[:, 0])
        z = np.mean(np.exp(6j * phi))
        ang[i] = np.angle(z) / 6
    return ang


def deux_grains(ang):
    """Sépare les colonnes en deux orientations (k-moyennes circulaires, période 60°)."""
    z = np.exp(6j * ang)
    ok = np.isfinite(ang)
    c = np.array([np.exp(6j * np.nanpercentile(ang, 10)), np.exp(6j * np.nanpercentile(ang, 90))])
    lab = np.zeros(len(ang), int)
    for _ in range(30):
        lab[ok] = np.argmin(np.abs(z[ok, None] - c[None]), axis=1)
        c = np.array([np.mean(z[ok & (lab == k)]) for k in (0, 1)])
        c /= np.abs(c)
    th = np.angle(c) / 6
    return lab, th


def tenseur_G(xy, idx, d, phi_ref):
    """G (n, 2, 2) avec r0_i = sum_l G[l, i] r_l ; NaN si moins de 4 voisins."""
    n = len(xy)
    k = np.arange(6) * np.pi / 3 + phi_ref
    ref = d * np.column_stack([np.cos(k), np.sin(k)])
    G = np.full((n, 2, 2), np.nan)
    for i in range(n):
        j = idx[i][idx[i] < n]
        if len(j) < 4:
            continue
        r = xy[j] - xy[i]
        r0 = ref[np.argmax(r @ ref.T, axis=1)]          # vecteur de référence le plus proche en direction
        if len(np.unique(r0, axis=0)) < len(r0):
            continue
        M, *_ = np.linalg.lstsq(r, r0, rcond=None)       # r0 = r @ M  ->  r0_i = sum_l r_l M[l, i]
        G[i] = M
    return G


# ------------------------------------------------------------------ Nye
def carte_nye(xy, G):
    ok = np.isfinite(G[:, 0, 0])
    x0, y0 = xy[ok].min(0) + 2.0
    x1, y1 = xy[ok].max(0) - 2.0
    gx = np.arange(x0, x1, PIX)
    gy = np.arange(y0, y1, PIX)
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    Gg = np.empty((2, 2) + X.shape)
    for l in range(2):
        for i in range(2):
            Gg[l, i] = griddata(xy[ok], G[ok, l, i], (X, Y), method="linear")
    dGdx = np.gradient(Gg, PIX, axis=2)
    dGdy = np.gradient(Gg, PIX, axis=3)
    M = np.zeros((9,) + X.shape)
    for i in range(2):                                   # alpha_i3 = -(d_x G_yi - d_y G_xi)
        M[3 * i + 2] = -(dGdx[1, i] - dGdy[0, i])
    M[np.isnan(M)] = 0.0
    return M, gx, gy


def controle_frank(M, gx, gy, y_gb, theta_deg, bande=12.0):
    sel = np.abs(gy - y_gb) <= bande
    L = gx[-1] - gx[0]
    b = np.array([M[2][:, sel].sum(), M[5][:, sel].sum()]) * PIX * PIX
    mes = np.linalg.norm(b) / L
    att = 2 * np.sin(np.radians(abs(theta_deg)) / 2)
    print(f"contrôle de Frank : |somme b| / L = {mes:.4f}, attendu 2 sin(theta/2) = {att:.4f} (rapport {mes / att:.3f})")
    return mes, att


def taches_le_long_du_joint(M, gx, gy, y_gb, a, theta, bande=6.0, marge=5.0):
    """Sans réseau : maxima du profil de |alpha| le long du joint, espacement, et vecteur de Burgers de chaque tache
    = -integrale de alpha_i3 sur sa cellule (de mi-chemin à mi-chemin entre taches voisines, |y - y_gb| <= bande)."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks
    sel = np.abs(gy - y_gb) <= bande
    A = np.hypot(M[2], M[5])[:, sel].sum(axis=1)
    A = gaussian_filter1d(A, 2.0)
    pk, _ = find_peaks(A, prominence=0.15 * A.max(), distance=int(2.5 / PIX))
    xs = gx[pk]
    ok = (xs >= gx[0] + marge) & (xs <= gx[-1] - marge)
    print(f"taches le long du joint (sans réseau) : {len(pk)}, dont {ok.sum()} à plus de {marge:.0f} Å des bords")
    out = dict(taches_x=xs)
    if len(xs) >= 3:
        sp = np.diff(xs)
        Dfb = (a / np.sqrt(2)) / (2 * np.sin(np.radians(theta) / 2)) if theta < 30 else np.nan
        print(f"   espacement médian {np.median(sp):.2f} Å (min {sp.min():.2f}, max {sp.max():.2f}) ; "
              f"Frank-Bilby 1/2<110> : {Dfb:.2f} Å")
        bords = np.concatenate([[gx[0]], 0.5 * (xs[1:] + xs[:-1]), [gx[-1]]])
        bs = []
        for k in range(1, len(xs) - 1):                     # cellules complètes seulement
            cx = (gx >= bords[k]) & (gx < bords[k + 1])
            b = -np.array([M[2][np.ix_(cx, sel)].sum(), M[5][np.ix_(cx, sel)].sum()]) * PIX * PIX
            bs.append(b)
            print(f"   tache x = {xs[k]:7.2f} Å : b = ({b[0]:+.2f}, {b[1]:+.2f}) Å, |b| = {np.linalg.norm(b):.2f} Å "
                  f"(|b|/a = {np.linalg.norm(b) / a:.3f})")
        nb = np.linalg.norm(bs, axis=1)
        print(f"   |b| médian des taches : {np.median(nb):.2f} Å, soit |b|/a = {np.median(nb) / a:.3f} "
              f"(parfaite 1/2<110> : 0.707 ; Shockley : 0.408)")
        out.update(taches_b=np.array(bs), espacement=float(np.median(sp)))
    return out


def methodes_simples(M, gx, gy, a, marge=5.0):
    """B1 et B2 avec le réglage unique de l'article (sigma 1 px, seuil 0,6 ; B1 dmin 3 px, B2 aire min 1 px),
    puis b = -integrale de alpha_i3 sur la cellule de Voronoï de chaque détection B1 (|dy| < 6 Å), comme « B1 + intégrale »."""
    from scipy.ndimage import gaussian_filter, maximum_filter, label as cc_label
    N = np.sqrt(M[2] ** 2 + M[5] ** 2 + M[8] ** 2)
    S = gaussian_filter(N, 1.0, mode="nearest")
    pk = (S == maximum_filter(S, size=7, mode="nearest")) & (S > 0.6 * S.max())
    b1 = np.array(np.nonzero(pk)).T.astype(float)
    lab, n = cc_label(S > 0.6 * S.max())
    b2 = np.array([[np.average(np.nonzero(lab == k)[0], weights=S[lab == k]),
                    np.average(np.nonzero(lab == k)[1], weights=S[lab == k])] for k in range(1, n + 1)]) if n else np.zeros((0, 2))
    out = {}
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    for nom, P in (("B1", b1), ("B2", b2)):
        if len(P) == 0:
            print(f"{nom} : aucune détection")
            continue
        xy = np.column_stack([gx[0] + P[:, 0] * PIX, gy[0] + P[:, 1] * PIX])
        inter = (xy[:, 0] >= gx[0] + marge) & (xy[:, 0] <= gx[-1] - marge)
        xs = np.sort(xy[inter, 0])
        print(f"{nom} (réglage unique) : {inter.sum()} détections hors bords"
              + (f", espacement médian {np.median(np.diff(xs)):.2f} Å" if len(xs) > 2 else ""))
        out[nom] = xy[inter]
        if nom == "B1":
            near = np.argmin(np.hypot(X[..., None] - xy[:, 0], Y[..., None] - xy[:, 1]), axis=-1)
            bs = []
            for k in np.nonzero(inter)[0]:
                m = (near == k) & (np.abs(Y - xy[k, 1]) < 6.0)
                bs.append(-np.array([M[2][m].sum(), M[5][m].sum()]) * PIX * PIX)
            nb = np.linalg.norm(bs, axis=1) if bs else np.array([])
            if len(nb):
                print(f"   B1 + intégrale : |b| médian {np.median(nb):.2f} Å (|b|/a {np.median(nb) / a:.3f}), "
                      f"de {nb.min():.2f} à {nb.max():.2f} Å")
            out["B1_b"] = np.array(bs)
    return out


# ------------------------------------------------------------------ chaîne complète
def direction_joint(M, gx, gy):
    """Angle (rad) et un point du joint. Pour chaque colonne x de la grille, y du maximum de |alpha| lissé ;
    droite ajustée sur ces points par RANSAC (robuste au bruit des grains et aux facettes courtes)."""
    from scipy.ndimage import gaussian_filter
    A = gaussian_filter(np.hypot(M[2], M[5]), 3.0)
    vmax = A.max(axis=1)
    keep = vmax > np.median(vmax)
    xs = gx[keep]
    ys = gy[np.argmax(A[keep], axis=1)]
    if len(xs) < 5:
        return 0.0, np.array([gx.mean(), gy.mean()])
    rng = np.random.default_rng(0)
    best, best_in = None, -1
    for _ in range(500):
        i, k = rng.choice(len(xs), 2, replace=False)
        if xs[i] == xs[k]:
            continue
        pente = (ys[k] - ys[i]) / (xs[k] - xs[i])
        r = np.abs(ys - (ys[i] + pente * (xs - xs[i]))) / np.sqrt(1 + pente ** 2)
        nin = int((r < 3.0).sum())
        if nin > best_in:
            best_in, best = nin, (r < 3.0)
    pente, origine = np.polyfit(xs[best], ys[best], 1)
    print(f"   droite du joint : {best_in} points sur {len(xs)} retenus")
    c = np.array([xs[best].mean(), origine + pente * xs[best].mean()])
    return np.arctan(pente), c


def analyse(xy, a, sortie=None, modele=None, redresser=True):
    d = a / np.sqrt(6)
    if redresser:
        idx0 = voisins(xy, d)
        _, th0 = deux_grains(angle_local(xy, idx0, d))
        dth0 = np.angle(np.exp(6j * (th0[1] - th0[0]))) / 6
        M0, gx0, gy0 = carte_nye(xy, tenseur_G(xy, idx0, d, th0[0] + dth0 / 2))
        psi, c = direction_joint(M0, gx0, gy0)
        psi = (psi + np.pi / 2) % np.pi - np.pi / 2
        print(f"joint incliné de {np.degrees(psi):.1f}° : rotation de {-np.degrees(psi):.1f}° pour le mettre le long de x")
        R = np.array([[np.cos(-psi), -np.sin(-psi)], [np.sin(-psi), np.cos(-psi)]])
        xy = (xy - c) @ R.T
    idx = voisins(xy, d)
    ang = angle_local(xy, idx, d)
    _, th = deux_grains(ang)
    dth = np.degrees(np.angle(np.exp(6j * (th[1] - th[0]))) / 6)
    phi_ref = th[0] + np.radians(dth) / 2                                         # milieu des deux grains
    print(f"grains : {np.degrees(th[0]):.2f}° et {np.degrees(th[1]):.2f}° ; désorientation projetée {abs(dth):.2f}° "
          f"(modulo 60°) ; référence {np.degrees(phi_ref):.2f}°")
    G = tenseur_G(xy, idx, d, phi_ref)
    print(f"G calculé pour {np.isfinite(G[:, 0, 0]).sum()} colonnes sur {len(xy)}")
    M, gx, gy = carte_nye(xy, G)
    # joint supposé le long de x (tourner l'image sinon) : maximum du profil de |alpha| selon y
    prof = (np.abs(M[2]) + np.abs(M[5])).sum(axis=0)
    y_gb = gy[np.argmax(prof)]
    print(f"joint repéré en y = {y_gb:.1f} Å")
    mes, att = controle_frank(M, gx, gy, y_gb, dth)
    res = dict(M=M, gx=gx, gy=gy, y_gb=y_gb, theta=abs(dth), frank_mesure=mes, frank_attendu=att, xy=xy, G=G)
    res.update(taches_le_long_du_joint(M, gx, gy, y_gb, a, abs(dth)))
    if modele:
        import evaluation as ev
        import entrainement as en
        net = ev.Ensemble([modele])
        H, B = net(M / net.scale)             # échelle fixe enregistrée dans le modèle (la même que pour les cartes simulées)
        dets = en.decode(H, B)
        marge = 5.0 / PIX
        dets = [q for q in dets if marge <= q[0] <= M.shape[1] - 1 - marge]
        print(f"{len(dets)} dislocations détectées (hors 5 Å de chaque bord)")
        L = gx[-1] - gx[0]
        if res["theta"] < 30:
            Dfb = (a / np.sqrt(2)) / (2 * np.sin(np.radians(res["theta"]) / 2))
            print(f"Frank-Bilby (cristal, 1/2<110>) : D = {Dfb:.2f} Å, soit {(L - 10) / Dfb:.1f} dislocations attendues "
                  f"sur {L - 10:.0f} Å")
        res["detections"] = dets
        res["simples"] = methodes_simples(M, gx, gy, a)
        fam = [en.FAMILIES[q[2]] if hasattr(en, "FAMILIES") else str(q[2]) for q in dets] if dets else []
        for q, f in zip(dets, fam):
            print(f"   x = {gx[0] + q[0] * PIX:7.2f} Å  y = {gy[0] + q[1] * PIX:7.2f} Å  famille {f}  b = {np.round(q[4], 2)}")
    if sortie:
        os.makedirs(sortie, exist_ok=True)
        np.savez_compressed(os.path.join(sortie, "nye_image.npz"), M=M, gx=gx, gy=gy, y_gb=y_gb,
                            theta=res["theta"], colonnes=xy, G=G)
        print("écrit :", os.path.join(sortie, "nye_image.npz"))
        figure(res, os.path.join(sortie, "nye_image.png"))
    return res


def figure(res, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    M, gx, gy, xy = res["M"], res["gx"], res["gy"], res["xy"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    ax[0].plot(xy[:, 0], xy[:, 1], ".", ms=2, color="0.3")
    ax[0].axhline(res["y_gb"], color="r", lw=0.8, ls="--")
    ax[0].set_title("colonnes atomiques (joint redressé)")
    A = np.hypot(M[2], M[5])
    ax[1].imshow(A.T, origin="lower", extent=[gx[0], gx[-1], gy[0], gy[-1]], cmap="jet",
                 vmax=np.percentile(A, 99.7))
    for q in res.get("detections", []):
        ax[1].plot(gx[0] + q[0] * PIX, gy[0] + q[1] * PIX, "wo", mfc="none", ms=9, mew=1.5)
    ax[1].set_title(f"|alpha_i3|, theta = {res['theta']:.1f}°, Frank {res['frank_mesure']:.3f} / {res['frank_attendu']:.3f}")
    for a_ in ax:
        a_.set_aspect("equal")
        a_.set_xlabel("x (Å)")
    ax[0].set_ylabel("y (Å)")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    print("écrit :", chemin)


# ------------------------------------------------------------------ contrôle synthétique
def bicristal(a, theta_deg, Lx=120.0, Ly=80.0, seed=0):
    """Deux réseaux triangulaires tournés de -theta/2 et +theta/2, joint en y = 0, colonnes en recouvrement retirées."""
    d = a / np.sqrt(6)
    rng = np.random.default_rng(seed)
    n = int(max(Lx, Ly) / d) + 10
    i, j = np.meshgrid(np.arange(-n, n), np.arange(-n, n), indexing="ij")
    base = np.column_stack([(i + 0.5 * j).ravel() * d, (j * np.sqrt(3) / 2).ravel() * d])
    pts = []
    for s in (-1, 1):
        t = np.radians(s * theta_deg / 2)
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        p = base @ R.T
        keep = (np.abs(p[:, 0]) < Lx / 2) & (p[:, 1] * s > 0) & (np.abs(p[:, 1]) < Ly / 2)
        pts.append(p[keep])
    xy = np.vstack(pts)
    t = cKDTree(xy)
    paires = t.query_pairs(0.6 * d)
    sup = {max(p) for p in paires}
    xy = np.delete(xy, list(sup), axis=0)
    return xy + rng.normal(0, 0.01, xy.shape)


def test(a=4.05):
    ok = True
    print("=== 1. réseau parfait tourné de 7° : G doit être une rotation et alpha nul ===")
    xy = bicristal(a, 0.0)
    t = np.radians(7)
    xy = xy @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]).T
    d = a / np.sqrt(6)
    idx = voisins(xy, d)
    G = tenseur_G(xy, idx, d, t)
    g = np.nanmedian(G, axis=0)
    print("G médian =", np.round(g, 4).tolist(), "(identité attendue)")
    ok &= np.allclose(g, np.eye(2), atol=0.01)
    print("\n=== 3. bicristal à 26.8° incliné de 20° : redressement automatique ===")
    xy = bicristal(4.05, 26.8)
    t = np.radians(20)
    r = analyse(xy @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]).T, a)
    ok &= abs(r["theta"] - 26.8) < 0.3 and abs(r["frank_mesure"] / r["frank_attendu"] - 1) < 0.05
    for th in (10.0, 24.8):
        print(f"\n=== 2. bicristal synthétique theta = {th}° : contrôle de Frank ===")
        r = analyse(bicristal(a, th), a)
        print(f"désorientation retrouvée {r['theta']:.2f}°")
        ok &= abs(r["theta"] - th) < 0.3 and abs(r["frank_mesure"] / r["frank_attendu"] - 1) < 0.05
    print("\nCONTRÔLE :", "OK" if ok else "ÉCHEC")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--image")
    ap.add_argument("--colonnes")
    ap.add_argument("--a", type=float, default=4.05, help="paramètre de maille (Å), Al 4.05, Cu 3.615")
    ap.add_argument("--pixel", type=float, help="taille de pixel en Å (sinon lue dans le fichier)")
    ap.add_argument("--sortie")
    ap.add_argument("--modele", help="réseau alpha_i3 seul, ex. modeles/unet_c3_g0.pt")
    ap.add_argument("--signal", default="auto", help="signal du fichier .emd : auto (DCFI si présent, sinon HAADF), HAADF, DCFI...")
    ap.add_argument("--binning", type=int, default=1, help="regroupe les pixels par n x n (images très suréchantillonnées)")
    ap.add_argument("--sans-recalage", action="store_true", help="moyenne la pile sans recalage (ex. signal DCFI déjà corrigé)")
    ap.add_argument("--separation", type=int, help="séparation minimale entre colonnes pour atomap (px) ; 3 px pour Al [111] à 0,249 Å/px")
    ap.add_argument("--image-seule", action="store_true", help="s'arrête après le repérage des colonnes (diagnostic)")
    ap.add_argument("--zone", help="x0,x1,y0,y1 en Å dans l'image (origine en haut à gauche) : ne garde que les colonnes de cette zone, "
                                   "par ex. un segment droit d'un joint facetté")
    a = ap.parse_args()
    if a.test:
        return test(a.a)
    if a.image:
        xy, im, p = colonnes_depuis_image(a.image, a.a, a.pixel, a.signal, a.binning, not a.sans_recalage,
                                          a.separation, a.sortie)
        if a.sortie:
            os.makedirs(a.sortie, exist_ok=True)
            with open(os.path.join(a.sortie, "colonnes.csv"), "w") as fh:
                fh.write("x,y\n" + "".join(f"{u:.4f},{v:.4f}\n" for u, v in xy))
    elif a.colonnes:
        xy = colonnes_depuis_csv(a.colonnes)
    else:
        raise SystemExit("donne --test, --image ou --colonnes")
    if a.image and a.image_seule:
        return
    if a.zone:
        x0, x1, y0, y1 = map(float, a.zone.split(","))
        dedans = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
        xy = xy[dedans]
        print(f"zone {a.zone} Å : {len(xy)} colonnes gardées")
    analyse(xy, a.a, a.sortie, a.modele)


if __name__ == "__main__":
    main()
