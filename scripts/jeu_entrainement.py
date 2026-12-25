"""
Révision article 1 -- Constructeur du jeu d'entraînement du nouveau réseau.

Entrées (lecture seule) :
  revision_article1/nye_tschopp/<métal>_<série>_<n>.npz      cartes M11..M33 (moyennes selon z), 0,5 Å/px
  revision_article1/inventaire_dxa_v2/etiquettes.csv         une étiquette DXA par dislocation
  GB_data/.../lammps15May15.<métal>.<série>_<n>.dat           en-tête : origine xlo de la boîte

Sortie : revision_article1/jeu_entrainement/
  verification_integrale.csv   b intégré du Nye (cellule de Voronoï de chaque étiquette) contre b DXA, tous joints
  verification_augmentations.csv  même contrôle sur des tuiles augmentées, par symétrie miroir
  validation.npz               tuiles de validation fixes (entrées 9 canaux + étiquettes), graine fixe
  apercu.png                   quelques tuiles avec étiquettes (famille + flèche b)
  meta.json                    échelle fixe, familles, paramètres d'augmentation

Principe
  - Gabarits : les 12 joints « gabarit » de l'inventaire (Cu, Al x [001] #1, #29 ; [110] #1, #23, #32 ; [111] #1).
    Aucun joint de test n'est utilisé ici.
  - Entrée : les 9 composantes signées alpha_ij, divisées par UNE échelle fixe commune (percentile 99,5 de |alpha|
    sur tous les gabarits). Pas de valeur absolue, pas de renormalisation par image.
  - Sortie visée : 7 cartes de probabilité (une par famille) + vecteur de Burgers (3 composantes, Å, repère de la carte).
  - Augmentations, toutes exactes pour un potentiel EAM :
      translation périodique selon x, décalage du joint selon y,
      miroirs Q = diag(q1, q2, q3) : alpha'_ij = det(Q) q_i q_j alpha_ij, b' = det(Q) q3 Q b (sens de ligne +z),
      changement d'échelle f (alpha' = alpha / f^2 : le contenu de Burgers est conservé), flou gaussien léger,
      intensité +-10 %, bruit blanc et bruit corrélé.
    Un troisième type de bruit (rayures le long des lignes de balayage) est RÉSERVÉ au test.
  - Paires serrées synthétiques : un cœur découpé dans un gabarit est ajouté près d'un cœur existant (3,5 à 6 Å).

Usage :
  python3 -u jeu_entrainement.py              contrôles + validation + aperçu
  from jeu_entrainement import TemplateBank, sample_tile, make_targets   (génération à la volée pendant l'entraînement)
"""
import csv
import glob
import json
import os
import re

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

BASE = os.environ.get("REV1_BASE", "/home/woguem/Projet_Machine_Learning_Julien")
REV = os.path.join(BASE, "revision_article1")
NYE = os.path.join(REV, "nye_tschopp")
LABELS = os.path.join(REV, "inventaire_dxa_v2", "etiquettes.csv")
GB_DATA = os.path.join(BASE, "GB_data")                       # lecture seule
OUT = os.path.join(REV, "jeu_entrainement")

FAMILIES = ["stair-rod 1/6<110>", "Hirth 1/3<100>", "Shockley 1/6<112>", "paire Shockley 1/3<110>",
            "Frank 1/3<111>", "parfaite 1/2<110>", "a<100>"]
COMPONENTS = [f"M{i}{j}" for i in (1, 2, 3) for j in (1, 2, 3)]

TILE = 96               # px (0,5 Å/px -> 48 Å)
PIX = 0.5               # Å/px de la tuile
Y_SHIFT = 10.0          # Å : décalage aléatoire du joint dans la tuile
SCALE_RANGE = (0.85, 1.15)
BLUR_MAX = 1.0          # px
RES_P = 0.5             # v3 : probabilité de dégrader la résolution d'une tuile
RES_RANGE = (0.5, 3.0)  # Å : résolution simulée (flou de largeur à mi-hauteur r, échantillonnage tous les r Å)
INTENSITY = 0.10
NOISE_P = 0.8           # probabilité d'ajouter du bruit
NOISE_MAX = 0.35        # niveau max (fraction de l'amplitude de la tuile)
CORR_LEN = (1.0, 3.0)   # px, bruit corrélé
PASTE_P = 0.25          # probabilité d'ajouter un cœur synthétique (paire serrée)
PASTE_R = (3.5, 5.0)    # Å : rayon plein / rayon de coupure du cœur découpé
PAIR_DIST = (3.5, 6.0)  # Å
MAX_LABELS = 24
HEAT_SIGMA = 1.5        # px
PIC_ENTIER = True       # v4 : H = 1 au pixel le plus proche de chaque cœur fiable (sinon ~14 % des cœurs seulement
                        # ont un pixel H > 0,99, donc un signal positif dans la perte focale)
B_RADIUS = 2.0          # px : rayon où la régression de b est supervisée
IGNORE_R = 4.0          # Å : zone ignorée autour d'une étiquette non fiable
VORONOI_HALF = 6.0      # Å : demi-hauteur de la bande d'intégration autour du joint
N_VAL = 600
SEED_VAL = 12345


# ============================================================
# Lecture
# ============================================================
def read_labels():
    rows = []
    with open(LABELS) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def box_header(metal, series, n):
    """(xlo, lx) de la boîte d'origine, lus dans l'en-tête du .dat."""
    d = os.path.join(GB_DATA, f"lammps15May2015_{metal}", f"lammps15May2015_{metal}")
    path = os.path.join(d, f"lammps15May15.{metal}.{series}_{n}.dat")
    with open(path) as f:
        for _ in range(40):
            line = f.readline()
            if "xlo" in line and "xhi" in line:
                lo, hi = map(float, line.split()[:2])
                return lo, hi - lo
    raise RuntimeError(f"pas de ligne xlo xhi dans {path}")


class Joint:
    """Une carte de Nye (9 composantes, (nx, ny)) et ses étiquettes dans le repère de la carte."""

    def __init__(self, metal, series, n, rows):
        z = np.load(os.path.join(NYE, f"{metal}_{series}_{n}.npz"))
        self.tag = f"{metal}_{series}_{n}"
        self.metal, self.alat = metal, float(z["alat"])
        self.x, self.y = np.asarray(z["x"], float), np.asarray(z["y"], float)
        self.lx = float(z["lx"])
        self.dx = self.lx / len(self.x)
        self.dy = float(self.y[1] - self.y[0])
        self.y_gb = float(z["y_gb"])
        self.M = np.stack([np.asarray(z[c], np.float32) for c in COMPONENTS])     # (9, nx, ny)
        xlo, lx0 = box_header(metal, series, n)
        nrep = max(1, int(round(self.lx / lx0)))
        lab = []
        for r in rows:
            b = np.array([float(r["bx_A"]), float(r["by_A"]), float(r["bz_A"])])
            fam = r["famille"]
            ok = r["fiable"] == "True" and fam in FAMILIES
            for k in range(nrep):        # carte de Nye éventuellement répliquée en x
                lab.append(dict(x=(float(r["x_A"]) + xlo + k * lx0) % self.lx, y=float(r["y_A"]),
                                fam=FAMILIES.index(fam) if ok else -1, b=b, ok=ok, role=r["role"]))
        self.labels = lab

    def voronoi_burgers(self, sign=1.0):
        """b intégré de alpha_i3 dans la cellule de Voronoï de chaque étiquette (bande |y - y_gb| < VORONOI_HALF)."""
        if not self.labels:
            return []
        X, Y = np.meshgrid(self.x, self.y, indexing="ij")
        band = np.abs(Y - self.y_gb) < VORONOI_HALF + 15
        P = np.array([[l["x"], l["y"]] for l in self.labels])
        ddx = X[band][:, None] - P[None, :, 0]
        ddx = (ddx + self.lx / 2) % self.lx - self.lx / 2
        near = np.argmin(np.hypot(ddx, Y[band][:, None] - P[None, :, 1]), axis=1)
        A3 = self.M[[2, 5, 8]][:, band]                    # M13, M23, M33
        yb = Y[band]
        out = []
        for k, l in enumerate(self.labels):
            m = (near == k) & (np.abs(yb - l["y"]) < VORONOI_HALF)
            out.append(sign * A3[:, m].sum(axis=1) * self.dx * self.dy)
        return out


# ============================================================
# Banque de gabarits et génération des tuiles
# ============================================================
class TemplateBank:
    def __init__(self, role="gabarit"):
        rows = read_labels()
        groups = {}
        for r in rows:
            groups.setdefault((r["metal"], r["serie"], int(r["numero"]), r["role"]), []).append(r)
        self.joints = []
        for (m, s, n, ro), rr in sorted(groups.items()):
            if ro == role and os.path.exists(os.path.join(NYE, f"{m}_{s}_{n}.npz")):
                self.joints.append(Joint(m, s, n, rr))
        if not self.joints:
            raise RuntimeError(f"aucun joint de rôle {role!r}")
        allv = np.concatenate([np.abs(j.M[:, :, np.abs(j.y - j.y_gb) < 20]).ravel() for j in self.joints])
        self.scale = float(np.percentile(allv, 99.5))
        self.cores = [(j, l) for j in self.joints for l in j.labels if l["ok"]]


def _sample_map(j, xs, ys):
    """Interpolation bilinéaire de la carte j aux points physiques (xs, ys), périodique en x."""
    ix = (xs - j.x[0]) / j.dx
    iy = np.clip((ys - j.y[0]) / j.dy, 0, len(j.y) - 1)
    return np.stack([map_coordinates(c, [ix, iy], order=1, mode="grid-wrap") for c in j.M])


def _place(j, rng, q1, q2, f, x0, yc):
    """Tuile (9, TILE, TILE) [axe 0 = x, axe 1 = y] et étiquettes transformées."""
    u = (np.arange(TILE) - TILE / 2 + 0.5) * PIX
    U, V = np.meshgrid(u, u, indexing="ij")
    xs = x0 + q1 * U / f
    ys = yc + q2 * V / f
    T = _sample_map(j, xs, ys) / f ** 2
    labs = []
    for l in j.labels:
        dxp = (l["x"] - x0 + j.lx / 2) % j.lx - j.lx / 2
        # toutes les images périodiques qui tombent dans la tuile
        for k in range(-3, 4):
            px = q1 * f * (dxp + k * j.lx) / PIX + TILE / 2 - 0.5
            py = q2 * f * (l["y"] - yc) / PIX + TILE / 2 - 0.5
            if -4 <= px < TILE + 4 and -4 <= py < TILE + 4:
                labs.append(dict(px=px, py=py, fam=l["fam"], ok=l["ok"], b=l["b"].copy(),
                                 bn=None if l.get("bn") is None else l["bn"].copy()))
    return T, labs


def _mirror(T, labs, q1, q2, q3):
    """Composantes tensorielles et b sous Q = diag(q1, q2, q3) (la géométrie est déjà miroir dans _place)."""
    q = np.array([q1, q2, q3], float)
    det = q1 * q2 * q3
    fac = np.array([det * q[i] * q[k] for i in range(3) for k in range(3)], np.float32)
    T = T * fac[:, None, None]
    for l in labs:
        l["b"] = det * q3 * q * l["b"]
        if l.get("bn") is not None:                 # Nye intégré de la carte complète (contrôle [2])
            l["bn"] = det * q3 * q * l["bn"]
    return T


def _paste_core(T, labs, bank, rng, f):
    """Ajoute un cœur découpé d'un gabarit à 3,5-6 Å d'un cœur fiable de la tuile (paire serrée)."""
    anchors = [l for l in labs if l["ok"] and 10 <= l["px"] < TILE - 10 and 10 <= l["py"] < TILE - 10]
    if not anchors or not bank.cores:
        return T
    a = anchors[rng.integers(len(anchors))]
    jj, core = bank.cores[rng.integers(len(bank.cores))]
    d = rng.uniform(*PAIR_DIST) * f / PIX * rng.choice([-1, 1])
    px, py = a["px"] + d, a["py"] + rng.uniform(-1.0, 1.0) * f / PIX
    if not (6 <= px < TILE - 6):
        return T
    if any(np.hypot(l["px"] - px, l["py"] - py) < PAIR_DIST[0] * f / PIX for l in labs):
        return T
    ii, kk = np.meshgrid(np.arange(TILE), np.arange(TILE), indexing="ij")
    xs = core["x"] + (ii - px) * PIX / f
    ys = core["y"] + (kk - py) * PIX / f
    r = np.hypot(ii - px, kk - py) * PIX / f
    w = np.clip((PASTE_R[1] - r) / (PASTE_R[1] - PASTE_R[0]), 0, 1)
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    C = _sample_map(jj, xs, ys) / f ** 2
    T = T + (C * w).astype(np.float32)
    labs.append(dict(px=px, py=py, fam=core["fam"], ok=True, b=core["b"].copy(), synth=True))
    return T


def noise_field(rng, shape, kind, level, amp, corr_len=2.0):
    """Bruit additif. kind : 'blanc', 'correle' (entraînement) ou 'rayures' (réservé au test)."""
    if kind == "blanc":
        n = rng.standard_normal(shape)
    elif kind == "correle":
        n = gaussian_filter(rng.standard_normal(shape), sigma=(0, corr_len, corr_len), mode="wrap")
        n /= n.std() + 1e-12
    elif kind == "rayures":          # décalage par ligne de balayage (le long de x) + bruit blanc faible
        n = np.repeat(rng.standard_normal(shape[:1] + (1,) + shape[2:]), shape[1], axis=1)
        n = n + 0.3 * rng.standard_normal(shape)
        n /= n.std() + 1e-12
    else:
        raise ValueError(kind)
    return (level * amp * n).astype(np.float32)


def _coarse(T, r):
    """Flou (FWHM = r Å) puis échantillonnage tous les r Å : tuile grossière (c, n, n)."""
    sig = r / 2.3548 / PIX
    B = gaussian_filter(T, sigma=(0, sig, sig), mode="nearest")
    st = r / PIX
    g = np.arange(0, TILE - 1 + 1e-9, st)
    GX, GY = np.meshgrid(g, g, indexing="ij")
    return np.stack([map_coordinates(c, [GX, GY], order=1, mode="nearest") for c in B]), st


def _fine(C, st):
    """Retour sur la grille de la tuile (interpolation bilinéaire)."""
    u = np.clip(np.arange(TILE) / st, 0, C.shape[1] - 1)
    UX, UY = np.meshgrid(u, u, indexing="ij")
    return np.stack([map_coordinates(c, [UX, UY], order=1, mode="nearest") for c in C]).astype(np.float32)


def sample_tile(bank, rng, mirrors=True, paste=True, noise=True, resolution=True):
    """Une tuile augmentée : entrée normalisée (9, TILE, TILE) et liste d'étiquettes (px, py, fam, ok, b)."""
    j = bank.joints[rng.integers(len(bank.joints))]
    q1, q2, q3 = (rng.choice([-1, 1], 3) if mirrors else (1, 1, 1))
    f = rng.uniform(*SCALE_RANGE)
    x0 = rng.uniform(0, j.lx)
    yc = j.y_gb + rng.uniform(-Y_SHIFT, Y_SHIFT)
    T, labs = _place(j, rng, q1, q2, f, x0, yc)
    T = _mirror(T, labs, q1, q2, q3)
    if paste and rng.random() < PASTE_P:
        T = _paste_core(T, labs, bank, rng, f)
    s = rng.uniform(0, BLUR_MAX)
    if s > 0.05:
        T = gaussian_filter(T, sigma=(0, s, s), mode="nearest")
    T = T * rng.uniform(1 - INTENSITY, 1 + INTENSITY)
    T = T / bank.scale
    r = rng.uniform(*RES_RANGE) if (resolution and rng.random() < RES_P) else PIX
    add_noise = noise and rng.random() < NOISE_P
    if add_noise:
        amp = float(np.percentile(np.abs(T), 99.5))
        kind = "blanc" if rng.random() < 0.5 else "correle"
        lv, cl = rng.uniform(0, NOISE_MAX), rng.uniform(*CORR_LEN)
    if r > PIX + 1e-6:
        # résolution dégradée : le bruit est ajouté à l'échelle de l'échantillonnage, comme sur un détecteur
        C, st = _coarse(T, r)
        if add_noise:
            C = C + noise_field(rng, C.shape, kind, lv, amp, max(cl / st, 0.5))
        T = _fine(C, st)
    elif add_noise:
        T = T + noise_field(rng, T.shape, kind, lv, amp, cl)
    # on garde aussi les étiquettes juste hors de la tuile (<= 4 px) : leur queue de gaussienne / zone ignorée y entre
    return T.astype(np.float32), labs, dict(joint=j.tag, q=(int(q1), int(q2), int(q3)), f=float(f), r=float(r))


def labels_array(labs):
    """Étiquettes en tableau fixe (MAX_LABELS, 7) : px, py, famille (-1 = ignorée), bx, by, bz, présent."""
    A = np.zeros((MAX_LABELS, 7), np.float32)
    for k, l in enumerate(labs[:MAX_LABELS]):
        A[k] = [l["px"], l["py"], l["fam"] if l["ok"] else -1, *l["b"], 1]
    return A


def make_targets(A):
    """Cibles depuis labels_array : heat (7, T, T), ignore (T, T) [1 = compté], breg (3, T, T), bmask (T, T)."""
    heat = np.zeros((len(FAMILIES), TILE, TILE), np.float32)
    keep = np.ones((TILE, TILE), np.float32)
    breg = np.zeros((3, TILE, TILE), np.float32)
    bmask = np.zeros((TILE, TILE), np.float32)
    ii, kk = np.meshgrid(np.arange(TILE), np.arange(TILE), indexing="ij")
    for px, py, fam, bx, by, bz, present in A:
        if present < 0.5:
            continue
        r2 = (ii - px) ** 2 + (kk - py) ** 2
        if fam < 0:
            keep[r2 <= (IGNORE_R / PIX) ** 2] = 0
            continue
        heat[int(fam)] = np.maximum(heat[int(fam)], np.exp(-r2 / (2 * HEAT_SIGMA ** 2)))
        if PIC_ENTIER:
            i, k = int(round(float(px))), int(round(float(py)))
            if 0 <= i < TILE and 0 <= k < TILE:
                heat[int(fam), i, k] = 1.0
        m = r2 <= B_RADIUS ** 2
        breg[:, m] = np.array([bx, by, bz], np.float32)[:, None]
        bmask[m] = 1
    return heat, keep, breg, bmask


# ============================================================
# Contrôles
# ============================================================
def tile_voronoi(T, labs, scale):
    """b intégré dans la tuile (cellule de Voronoï, bande +-VORONOI_HALF autour de chaque étiquette)."""
    pts = labs                                   # partition avec TOUTES les étiquettes (fiables ou non)
    if not any(l["ok"] for l in pts):
        return []
    ii, kk = np.meshgrid(np.arange(TILE), np.arange(TILE), indexing="ij")
    P = np.array([[l["px"], l["py"]] for l in pts])
    d = np.hypot(ii[..., None] - P[:, 0], kk[..., None] - P[:, 1])
    near = np.argmin(d, axis=-1)
    out = []
    for k, l in enumerate(pts):
        m = (near == k) & (np.abs(kk - l["py"]) < VORONOI_HALF / PIX)
        inside = l["ok"] and 14 <= l["px"] < TILE - 14 and 14 <= l["py"] < TILE - 14
        out.append((l, T[[2, 5, 8]][:, m].sum(axis=1) * scale * PIX * PIX if inside else None))
    return out


def check_integral(sign):
    """b(Voronoï du Nye) contre b(DXA), pour tous les joints disponibles."""
    rows = read_labels()
    groups = {}
    for r in rows:
        groups.setdefault((r["metal"], r["serie"], int(r["numero"]), r["role"]), []).append(r)
    res = []
    for (m, s, n, ro), rr in sorted(groups.items()):
        if not os.path.exists(os.path.join(NYE, f"{m}_{s}_{n}.npz")):
            continue
        j = Joint(m, s, n, rr)
        nrep = len(j.labels) // max(1, len(rr))
        for l, bn in zip(j.labels[::max(1, nrep)], j.voronoi_burgers(sign)[::max(1, nrep)]):
            nb, nd = np.linalg.norm(bn), np.linalg.norm(l["b"])
            res.append(dict(metal=m, serie=s, numero=n, role=ro, famille=FAMILIES[l["fam"]] if l["ok"] else "non_fiable",
                            b_dxa=" ".join(f"{v:.3f}" for v in l["b"]), b_nye=" ".join(f"{v:.3f}" for v in bn),
                            cos=round(float(bn @ l["b"] / (nb * nd + 1e-12)), 4), rapport_normes=round(float(nb / (nd + 1e-12)), 4)))
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    bank = TemplateBank()
    print(f"Gabarits : {len(bank.joints)} joints, {len(bank.cores)} cœurs fiables ; échelle fixe = {bank.scale:.4g}")
    for j in bank.joints:
        c = np.bincount([l["fam"] for l in j.labels if l["ok"]], minlength=len(FAMILIES))
        print(f"  {j.tag:18s} lx={j.lx:7.2f} Å  étiquettes={len(j.labels):3d}  par famille={c.tolist()}")

    # 1) Signe et cohérence Nye / DXA (repère de la carte)
    res = check_integral(+1.0)
    cos = np.array([r["cos"] for r in res if r["role"] != "nye_invalide" and r["famille"] != "non_fiable"])
    sign = 1.0 if np.median(cos) >= 0 else -1.0
    if sign < 0:
        res = check_integral(-1.0)
        cos = -cos
    with open(os.path.join(OUT, "verification_integrale.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    print(f"\n[1] Nye intégré contre DXA ({len(cos)} étiquettes fiables hors nye_invalide) : signe = {sign:+.0f}")
    for role in ("gabarit", "test"):
        rr = [r for r in res if r["role"] == role and r["famille"] != "non_fiable"]
        if rr:
            c = np.array([r["cos"] for r in rr])
            q = np.array([r["rapport_normes"] for r in rr])
            print(f"    {role:8s} n={len(rr):3d}  cos médian={np.median(c):.3f}  cos<0,9 : {int((c < 0.9).sum())}  "
                  f"|b_nye|/|b_dxa| médian={np.median(q):.3f} (10-90 % : {np.percentile(q, 10):.2f}-{np.percentile(q, 90):.2f})")

    # 2) Les augmentations sont exactes : Nye intégré dans la tuile = Nye intégré de la carte complète, transformé
    for j in bank.joints:
        for l, bn in zip(j.labels, j.voronoi_burgers(sign)):
            l["bn"] = bn
    rng = np.random.default_rng(0)
    stats = {}
    for _ in range(400):
        T, labs, info = sample_tile(bank, rng, paste=False, noise=False, resolution=False)
        for l, bt in tile_voronoi(T, labs, bank.scale):
            if bt is None or l.get("bn") is None or np.linalg.norm(l["bn"]) < 1e-6:
                continue
            c = float(sign * bt @ l["bn"] / (np.linalg.norm(bt) * np.linalg.norm(l["bn"]) + 1e-12))
            stats.setdefault(info["q"], []).append(c)
    for j in bank.joints:
        for l in j.labels:
            l.pop("bn", None)
    rows = []
    print("\n[2] Augmentations (miroir q1 q2 q3) : cos(Nye intégré dans la tuile, Nye de la carte complète transformé)")
    for q, v in sorted(stats.items()):
        v = np.array(v)
        rows.append(dict(q=str(q), n=len(v), cos_median=round(float(np.median(v)), 4), frac_cos_lt_0p9=round(float((v < 0.9).mean()), 4)))
        print(f"    q={q}  n={len(v):4d}  cos médian={np.median(v):.3f}  part cos<0,9={(v < 0.9).mean():.2f}")
    with open(os.path.join(OUT, "verification_augmentations.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # 3) Validation fixe
    rng = np.random.default_rng(SEED_VAL)
    X = np.zeros((N_VAL, 9, TILE, TILE), np.float16)
    L = np.zeros((N_VAL, MAX_LABELS, 7), np.float32)
    src = []
    for k in range(N_VAL):
        T, labs, info = sample_tile(bank, rng)
        X[k], L[k] = T, labels_array(labs)
        src.append(f"{info['joint']} q={info['q']} f={info['f']:.3f}")
    np.savez_compressed(os.path.join(OUT, "validation.npz"), X=X, labels=L, source=np.array(src))
    print(f"\n[3] validation.npz : {N_VAL} tuiles {TILE}x{TILE}, {int((L[..., 6] > 0).sum())} étiquettes")

    # 4) Aperçu
    preview(bank, os.path.join(OUT, "apercu.png"))

    meta = dict(families=FAMILIES, components=COMPONENTS, scale=bank.scale, nye_sign=sign, tile=TILE, pixel_A=PIX,
                templates=[j.tag for j in bank.joints], scale_range=SCALE_RANGE, blur_max_px=BLUR_MAX,
                res_p=RES_P, res_range_A=RES_RANGE,
                intensity=INTENSITY, noise_p=NOISE_P, noise_max=NOISE_MAX, corr_len_px=CORR_LEN,
                noise_train=["blanc", "correle"], noise_test_only=["rayures"], paste_p=PASTE_P,
                pair_dist_A=PAIR_DIST, heat_sigma_px=HEAT_SIGMA, pic_entier=PIC_ENTIER, b_radius_px=B_RADIUS, ignore_r_A=IGNORE_R,
                labels_columns=["px", "py", "famille(-1=ignorée)", "bx_A", "by_A", "bz_A", "présent"],
                axes="tuile[c, ix, iy] : axe 1 = x (le long du joint), axe 2 = y (normale au joint)")
    with open(os.path.join(OUT, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1, ensure_ascii=False)
    print(f"\nRésultats dans {OUT}")


def preview(bank, path, n=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = ["#257de0", "#f47230", "#00b894", "#8e44ad", "#c0392b", "#2c3e50", "#d4a017"]
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    rng = np.random.default_rng(7)
    fig, axs = plt.subplots(2, n // 2, figsize=(3.2 * n // 2, 7.4))
    for ax in axs.ravel():
        T, labs, info = sample_tile(bank, rng)
        img = np.sqrt(T[2] ** 2 + T[5] ** 2 + T[8] ** 2).T
        ax.imshow(img, origin="lower", cmap="gray_r", extent=(0, TILE * PIX, 0, TILE * PIX))
        for l in labs:
            x, y = (l["px"] + 0.5) * PIX, (l["py"] + 0.5) * PIX
            if not l["ok"]:
                ax.plot(x, y, "x", color="k", ms=7)
                continue
            ax.plot(x, y, markers[l["fam"]], mfc="none", mec=colors[l["fam"]], mew=1.6, ms=9)
            ax.annotate("", xy=(x + 2 * l["b"][0], y + 2 * l["b"][1]), xytext=(x, y),
                        arrowprops=dict(arrowstyle="->", color=colors[l["fam"]], lw=1.2))
        ax.set_title(f"{info['joint']}\nq={info['q']} f={info['f']:.2f}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    h = [Line2D([], [], ls="", marker=markers[k], mfc="none", mec=colors[k], mew=1.6, label=FAMILIES[k]) for k in range(len(FAMILIES))]
    h.append(Line2D([], [], ls="", marker="x", color="k", label="non fiable (ignorée)"))
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("Tuiles d'entraînement : |alpha_i3| (gris), étiquette DXA (symbole) et b dans le plan (flèche, x2)", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
