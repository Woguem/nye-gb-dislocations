"""
Révision article 1 -- Tenseur de Nye pour toute la base de Tschopp ([001], [110], [111], Cu et Al).

Généralise Nye_Tensor_Cu_001.py + Interpolation_for_Synthetic_Cu_001_GB.py (même formule de
alpha, même calcul de G avec atomman), avec quatre corrections :

1. Référence : au lieu d'une orientation fixe ([27 1 0], celle du gabarit Sigma365), l'orientation
   de chaque grain est lue sur les atomes (PTM d'OVITO) et la référence est l'orientation MÉDIANE
   des deux grains, en tenant compte de la symétrie cubique. Chaque grain est alors à au plus
   ~31° de la référence (association des voisins possible), pour tous les axes et tous les angles.
2. Seuls x (le long du joint) et z (axe de flexion) sont périodiques. Les .dat de Tschopp n'ont
   qu'un joint, avec des bords libres selon y : on travaille dans une bande autour du joint.
3. Les images périodiques sont décalées de la LONGUEUR DE LA BOÎTE (et non de max - min des
   positions) : plus de bande manquante à la couture.
4. Toutes les composantes sont gardées, signées (A11 ... A33), en 3D et moyennées selon z.

Contrôle physique pour chaque joint : contenu en vecteur de Burgers par unité de longueur,
intégrale de alpha_i3 sur la bande, comparé à la valeur de Frank 2 sin(theta/2), avec theta
l'angle entre les deux grains (désorientation) mesuré sur les atomes.

Convention (identique au script d'origine) : alpha_ij = - e_jkl d_k G_li, donc alpha_i3 = lignes
selon z (axe de flexion), i = composante du vecteur de Burgers.

Lecture seule dans GB_data/. Sorties dans revision_article1/nye_tschopp/ :
    <métal>_<série>_<n>.npz   x, y, z (axes de grille, Å), A11..A33 (3D, float32),
                              M11..M33 (moyennes selon z, 2D), métadonnées
    controle.csv              une ligne par joint : désorientation, contenu de Burgers mesuré
                              et attendu, fraction d'atomes sans G, durée (reconstruit à chaque passage)

Chaque joint tourne dans un processus séparé : un plantage n'arrête pas les autres joints.
"""

import os
import sys
import re
import csv
import glob
import time
import inspect
import warnings
from math import ceil

import numpy as np
from scipy.spatial import Delaunay
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial.transform import Rotation

warnings.filterwarnings("ignore", message=".*OVITO.*PyPI")

# ============================================================
# Chemins et paramètres
# ============================================================
BASE = "/home/woguem/Projet_Machine_Learning_Julien"
GB_DATA = os.path.join(BASE, "GB_data")                    # lecture seule
OUT = os.path.join(BASE, "revision_article1", "nye_tschopp")

METALS = {"Cu": 3.615, "Al": 4.05}                          # paramètre de maille (Å)
SERIES = ["stgb001", "stgb110", "stgb111"]
ONLY = None             # ex. [("Cu", "stgb001", 1)] pour un test rapide ; None = tout

PIXEL = 0.5             # Å, comme le script d'origine
BAND = 30.0             # Å : demi-largeur de la carte autour du joint
MARGIN = 6.0            # Å : atomes en plus de chaque côté (supprimés après dérivation)
GHOST = 4.0             # Å : épaisseur des images périodiques (cutoff du script d'origine)
NEIGHBOR_CUTOFF = 0.85  # x a : entre 1ers (0,707 a) et 2es voisins (1,0 a)
THETA_MAX = 40.0        # degrés, tolérance d'association d'atomman (si le paramètre existe)
MIN_COORD = 4           # voisins minimum pour garder un atome dans le calcul de G
MIN_CELL = 2.5          # x cutoff : taille minimale de boîte en x et z (réplication sinon)
TIMEOUT_S = 1800        # s : délai maximal par joint
MAX_TRIES = 3           # essais par joint en cas de « Segmentation fault »
EDGE_EXCLUDE = 40.0     # Å près des bords en y, ignorés pour repérer joint et grains
GRAIN_DIST = 12.0       # Å : atomes à plus de cette distance du joint = intérieur des grains


# ============================================================
# Symétrie cubique et orientations
# ============================================================
def cubic_rotations():
    mats = []
    for perm in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
        for signs in np.ndindex(2, 2, 2):
            m = np.zeros((3, 3))
            for r, c in enumerate(perm):
                m[r, c] = 1 - 2 * signs[r]
            if np.linalg.det(m) > 0:
                mats.append(m)
    return np.array(mats)                    # 24 rotations


SYM = cubic_rotations()


def mean_orientation(R):
    """Orientation moyenne (matrices v_boîte = R v_cristal), chaque atome ramené
    à l'équivalent symétrique le plus proche de la première orientation."""
    R0 = R[0]
    aligned = []
    for Ri in R:
        cand = Ri[None] @ SYM                                # R_i S
        tr = np.einsum("kij,ij->k", cand, R0)                # trace(R_i S R0^T)
        aligned.append(cand[np.argmax(tr)])
    q = Rotation.from_matrix(np.array(aligned)).as_quat()
    q *= np.sign(q @ q[0])[:, None]
    q = q.mean(axis=0)
    return Rotation.from_quat(q / np.linalg.norm(q)).as_matrix()


def median_reference(R1, R2):
    """Désorientation (degrés), axe (repère boîte) et orientation médiane des deux grains.
    Parmi les 24 descriptions équivalentes, on garde celles dont l'axe de rotation est l'axe de
    flexion (z de la boîte), puis la plus petite rotation. Sans cette contrainte, les joints [110]
    proches de la macle Sigma3 seraient décrits par la rotation de 60° autour de <111> (axe hors
    de z), ce qui ne correspond pas à des dislocations alignées selon l'axe de flexion."""
    cand = R2[None] @ SYM
    deltas = cand @ R1.T                                     # rotation grain 1 -> grain 2 (boîte)
    ang = np.degrees(np.arccos(np.clip((np.trace(deltas, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    rvs = Rotation.from_matrix(deltas).as_rotvec()
    along_z = np.abs(rvs[:, 2]) / (np.linalg.norm(rvs, axis=1) + 1e-12) > 0.98
    if along_z.any():
        ang = np.where(along_z, ang, np.inf)
    k = int(np.argmin(ang))
    rv = Rotation.from_matrix(deltas[k]).as_rotvec()
    R_ref = Rotation.from_rotvec(rv / 2).as_matrix() @ R1
    axis = rv / (np.linalg.norm(rv) + 1e-12)
    return float(ang[k]), axis, R_ref


# ============================================================
# Étape OVITO : position du joint, orientations des grains
# ============================================================
def grains_from_ptm(path):
    from ovito.io import import_file
    from ovito.modifiers import PolyhedralTemplateMatchingModifier

    pipe = import_file(path)

    def set_pbc(frame, data):
        data.cell_.pbc = (True, False, True)

    pipe.modifiers.append(set_pbc)
    pipe.modifiers.append(PolyhedralTemplateMatchingModifier(output_orientation=True))
    data = pipe.compute()
    pos = np.asarray(data.particles.positions)
    st = np.asarray(data.particles["Structure Type"])
    quat = np.asarray(data.particles["Orientation"])        # (x, y, z, w)

    y = pos[:, 1]
    lo, hi = y.min() + EDGE_EXCLUDE, y.max() - EDGE_EXCLUDE
    other = (st != 1) & (y > lo) & (y < hi)
    hist, edges = np.histogram(y[other], bins=max(10, int((hi - lo) / 2)))
    k = int(np.argmax(hist))
    y_gb = 0.5 * (edges[k] + edges[k + 1])

    rng = np.random.default_rng(0)
    out = []
    for side in (-1, 1):
        sel = np.nonzero((st == 1) & (side * (y - y_gb) > GRAIN_DIST) & (y > lo) & (y < hi))[0]
        if len(sel) < 50:
            raise RuntimeError(f"seulement {len(sel)} atomes CFC du côté {side:+d} du joint "
                               f"(joint repéré à y = {y_gb:.1f} Å, atomes de {y.min():.1f} à {y.max():.1f} Å)")
        if len(sel) > 1500:
            sel = rng.choice(sel, 1500, replace=False)
        R = Rotation.from_quat(np.asarray(quat[sel], dtype=float).reshape(-1, 4)).as_matrix()
        out.append(mean_orientation(R))
    return y_gb, out[0], out[1]


# ============================================================
# Étape atomman : G par atome
# ============================================================
def lattice_correspondence(path, alat, R_ref, y_gb):
    import atomman as am

    system = am.load("atom_data", path)
    system.pbc = (True, False, True)
    # On ne garde qu'une bande autour du joint (plus large que la carte) : élimine les atomes
    # près des surfaces libres ou hors de la boîte, qui peuvent faire planter la liste de voisins.
    y_all = np.asarray(system.atoms.pos)[:, 1]
    band = np.abs(y_all - y_gb) < BAND + MARGIN + 3 * NEIGHBOR_CUTOFF * alat
    if not band.all():
        system = am.System(atoms=system.atoms[band], box=system.box, pbc=system.pbc,
                           symbols=system.symbols)
    cut = NEIGHBOR_CUTOFF * alat
    lx = system.box.lx
    lz = system.box.lz
    nx = max(1, ceil(MIN_CELL * cut / lx))
    nz = max(1, ceil(MIN_CELL * cut / lz))
    if nx > 1 or nz > 1:
        system = system.supersize(nx, 1, nz)

    p_vectors = alat * np.array([[0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
                                 [-0.5, 0.5, 0.0], [-0.5, 0.0, 0.5], [0.0, -0.5, 0.5],
                                 [0.5, -0.5, 0.0], [0.5, 0.0, -0.5], [0.0, 0.5, -0.5],
                                 [-0.5, -0.5, 0.0], [-0.5, 0.0, -0.5], [0.0, -0.5, -0.5]])
    # axes : lignes = directions du cristal de référence le long de x, y, z de la boîte.
    # Avec v_boîte = R_ref v_cristal, la direction cristalline le long de x est la 1re ligne de R_ref.
    axes = R_ref.copy()
    neighbors = system.neighborlist(cutoff=cut)
    # atomman (Strain.solve_G) plante si un atome n'a qu'un voisin reconnu : on retire les atomes
    # presque isolés (moins de MIN_COORD voisins), qui sont près des surfaces libres, loin du joint.
    coord = np.asarray(neighbors.coord)
    keep = coord >= MIN_COORD
    if not keep.all():
        print(f"  {int((~keep).sum())} atome(s) avec moins de {MIN_COORD} voisins retiré(s) "
              f"(y = {np.round(np.asarray(system.atoms.pos)[~keep, 1], 1)[:10]} Å)", flush=True)
        system = am.System(atoms=system.atoms[keep], box=system.box, pbc=system.pbc,
                           symbols=system.symbols)
        neighbors = system.neighborlist(cutoff=cut)
    kwargs = dict(neighbors=neighbors, p_vectors=p_vectors, axes=axes)
    if "theta_max" in inspect.signature(am.defect.Strain).parameters:
        kwargs["theta_max"] = THETA_MAX
    strain = am.defect.Strain(system, **kwargs)
    G = np.asarray(strain.G, dtype=float)                   # (N, 3, 3)
    pos = np.asarray(system.atoms.pos, dtype=float)
    return pos, G, system.box.lx, system.box.lz, nx, nz


# ============================================================
# Interpolation et alpha
# ============================================================
def nye_on_grid(pos, G, y_gb, lx, lz):
    """Grille périodique en x et z, bande |y - y_gb| < BAND. Renvoie axes et alpha (9 x 3D)."""
    sel = np.abs(pos[:, 1] - y_gb) < BAND + MARGIN
    p, g = pos[sel].copy(), G[sel].reshape(-1, 9)
    ok = np.all(np.isfinite(g), axis=1)
    frac_bad = 1 - ok.mean()
    p, g = p[ok], g[ok]
    p[:, 0] = np.mod(p[:, 0], lx)
    p[:, 2] = np.mod(p[:, 2], lz)

    # Images périodiques en x et z, décalées de la longueur de la boîte
    imgs_p, imgs_g = [p], [g]
    for dx in (-lx, 0.0, lx):
        for dz in (-lz, 0.0, lz):
            if dx == 0.0 and dz == 0.0:
                continue
            q = p + np.array([dx, 0.0, dz])
            m = (q[:, 0] > -GHOST) & (q[:, 0] < lx + GHOST) & (q[:, 2] > -GHOST) & (q[:, 2] < lz + GHOST)
            imgs_p.append(q[m])
            imgs_g.append(g[m])
    P, Gv = np.vstack(imgs_p), np.vstack(imgs_g)

    nx, nz = max(4, round(lx / PIXEL)), max(4, round(lz / PIXEL))
    x = np.arange(nx) * lx / nx
    z = np.arange(nz) * lz / nz
    y = np.arange(y_gb - BAND - PIXEL, y_gb + BAND + 1.5 * PIXEL, PIXEL)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    interp = LinearNDInterpolator(Delaunay(P), Gv)
    Gq = interp(np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])).reshape(X.shape + (3, 3))
    Gq = np.nan_to_num(Gq)

    dx, dy, dz = lx / nx, PIXEL, lz / nz

    def d(f, axis):
        if axis == 0:
            return (np.roll(f, -1, 0) - np.roll(f, 1, 0)) / (2 * dx)
        if axis == 2:
            return (np.roll(f, -1, 2) - np.roll(f, 1, 2)) / (2 * dz)
        return np.gradient(f, dy, axis=1)

    Gc = lambda a, b: Gq[..., a - 1, b - 1]               # G_ab (indices 1..3)
    A = {
        "A11": -d(Gc(3, 1), 1) + d(Gc(2, 1), 2), "A12": d(Gc(3, 1), 0) - d(Gc(1, 1), 2),
        "A13": -d(Gc(2, 1), 0) + d(Gc(1, 1), 1),
        "A21": -d(Gc(3, 2), 1) + d(Gc(2, 2), 2), "A22": d(Gc(3, 2), 0) - d(Gc(1, 2), 2),
        "A23": -d(Gc(2, 2), 0) + d(Gc(1, 2), 1),
        "A31": -d(Gc(3, 3), 1) + d(Gc(2, 3), 2), "A32": d(Gc(3, 3), 0) - d(Gc(1, 3), 2),
        "A33": -d(Gc(2, 3), 0) + d(Gc(1, 3), 1),
    }
    # On retire une rangée à chaque bord en y (dérivée décentrée)
    A = {k: v[:, 1:-1, :].astype(np.float32) for k, v in A.items()}
    return x, y[1:-1], z, A, frac_bad, (dx, dy, dz)


def burgers_content(A, spacing, lx):
    """Contenu en vecteur de Burgers par unité de longueur : intégrale de alpha_i3 (moyennée en z)."""
    dx, dy, _ = spacing
    return np.array([A[f"A{i}3"].mean(axis=2).sum() * dx * dy / lx for i in (1, 2, 3)])


# ============================================================
# Main
# ============================================================
def joint_files():
    """[(métal, série, numéro, chemin)] dans l'ordre."""
    out = []
    for metal in METALS:
        d = os.path.join(GB_DATA, f"lammps15May2015_{metal}", f"lammps15May2015_{metal}")
        for series in SERIES:
            files = sorted(glob.glob(os.path.join(d, f"lammps15May15.{metal}.{series}_*.dat")),
                           key=lambda p: int(re.search(r"_(\d+)\.dat$", p).group(1)))
            for path in files:
                n = int(re.search(r"_(\d+)\.dat$", path).group(1))
                if ONLY is None or (metal, series, n) in ONLY:
                    out.append((metal, series, n, path))
    return out


def process_one(metal, series, n, path):
    """Calcule et enregistre un joint (appelé dans un processus séparé)."""
    alat = METALS[metal]
    tag = f"{metal}_{series}_{n}"
    t0 = time.time()
    y_gb, R1, R2 = grains_from_ptm(path)
    theta, axis, R_ref = median_reference(R1, R2)
    pos, G, lx, lz, nx, nz = lattice_correspondence(path, alat, R_ref, y_gb)
    x, y, z, A, frac_bad, spacing = nye_on_grid(pos, G, y_gb, lx, lz)
    B = burgers_content(A, spacing, lx)
    frank = 2 * np.sin(np.radians(theta) / 2)
    ratio = np.linalg.norm(B) / frank if frank > 0 else np.nan
    dt = time.time() - t0
    np.savez_compressed(
        os.path.join(OUT, f"{tag}.npz"), x=x, y=y, z=z, **A,
        **{"M" + k[1:]: v.mean(axis=2) for k, v in A.items()},
        metal=metal, serie=series, numero=n, alat=alat, pixel=PIXEL,
        y_gb=y_gb, lx=lx, lz=lz, replication=(nx, nz), desorientation_deg=theta,
        axe_rotation_boite=axis, R_grain1=R1, R_grain2=R2, R_ref=R_ref,
        burgers_par_longueur=B, frank_par_longueur=frank, atomes_sans_G=frac_bad, duree_s=dt)
    flag = "" if 0.9 < ratio < 1.1 and abs(axis[2]) > 0.99 else "  <-- à vérifier"
    print(f"[OK] {tag:18s} désorientation={theta:7.3f}° axe·z={abs(axis[2]):.3f} | "
          f"Burgers mesuré/Frank = {np.linalg.norm(B):.4f}/{frank:.4f} = {ratio:.3f} | "
          f"sans G={100 * frac_bad:.1f} % | {dt:.0f} s{flag}", flush=True)


def rebuild_control(failures):
    """controle.csv reconstruit à partir de tous les .npz (et des échecs de ce passage)."""
    rows = []
    for metal, series, n, _ in joint_files():
        f = os.path.join(OUT, f"{metal}_{series}_{n}.npz")
        if os.path.exists(f):
            d = np.load(f)
            B, frank, ax = d["burgers_par_longueur"], float(d["frank_par_longueur"]), d["axe_rotation_boite"]
            rows.append(dict(metal=metal, serie=series, numero=n,
                             desorientation_deg=round(float(d["desorientation_deg"]), 3),
                             axe_rotation_z=round(float(abs(ax[2])), 4),
                             B1=round(float(B[0]), 5), B2=round(float(B[1]), 5), B3=round(float(B[2]), 5),
                             B_mesure=round(float(np.linalg.norm(B)), 5), B_frank=round(frank, 5),
                             rapport=round(float(np.linalg.norm(B) / frank), 4) if frank > 0 else "",
                             atomes_sans_G=round(float(d["atomes_sans_G"]), 4) if "atomes_sans_G" in d else "",
                             replication="x".join(str(int(v)) for v in d["replication"]),
                             duree_s=round(float(d["duree_s"]), 1) if "duree_s" in d else ""))
        elif (metal, series, n) in failures:
            rows.append(dict(metal=metal, serie=series, numero=n, erreur=failures[(metal, series, n)]))
    fields = ["metal", "serie", "numero", "desorientation_deg", "axe_rotation_z", "B1", "B2", "B3",
              "B_mesure", "B_frank", "rapport", "atomes_sans_G", "replication", "duree_s", "erreur"]
    with open(os.path.join(OUT, "controle.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


def main():
    """Chaque joint est calculé dans un processus séparé : un plantage (ex. « Segmentation
    fault » dans une bibliothèque compilée) ne fait échouer que ce joint, qui est noté."""
    import subprocess
    os.makedirs(OUT, exist_ok=True)
    failures = {}
    for metal, series, n, path in joint_files():
        tag = f"{metal}_{series}_{n}"
        if os.path.exists(os.path.join(OUT, f"{tag}.npz")):
            print(f"[déjà fait] {tag}", flush=True)
            continue
        for attempt in range(1, MAX_TRIES + 1):          # les « Segmentation fault » sont aléatoires
            try:
                r = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "--un", metal, series, str(n)],
                                   timeout=TIMEOUT_S)
                code = r.returncode
            except subprocess.TimeoutExpired:
                code = "délai dépassé"
            if code != -11 or attempt == MAX_TRIES:
                break
            print(f"  [plantage] {tag} : nouvel essai ({attempt + 1}/{MAX_TRIES})", flush=True)
        if code != 0:
            why = "Segmentation fault" if code == -11 else f"code {code}"
            print(f"[ÉCHEC] {tag}: {why}", flush=True)
            failures[(metal, series, n)] = why
    rebuild_control(failures)
    print(f"\n{len(failures)} échec(s). Contrôle : {os.path.join(OUT, 'controle.csv')}")


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--un":
        m, se, num = sys.argv[2], sys.argv[3], int(sys.argv[4])
        p = next(path for (a, b, c, path) in joint_files() if (a, b, c) == (m, se, num))
        import faulthandler, traceback
        faulthandler.enable()          # en cas de « Segmentation fault », affiche la ligne Python en cause
        try:
            process_one(m, se, num, p)
        except Exception as e:
            print(f"[ÉCHEC] {m}_{se}_{num}: {type(e).__name__}: {e}", flush=True)
            print(traceback.format_exc(), flush=True)
            sys.exit(1)
    else:
        main()
