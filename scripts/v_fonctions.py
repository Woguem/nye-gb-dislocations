# Tests à réponse connue des fonctions du projet (decode, match, B1, B2, cibles, miroir dans le code).
# À lancer depuis revision_article1/. Chaque test affiche OK ou ÉCHEC.
import os, sys
sys.path.insert(0, os.getcwd())          # modules du projet pris dans le dossier courant
import numpy as np
import jeu_entrainement as je
import entrainement as en
import evaluation as ev

def check(nom, cond, detail=""):
    print(f"{'OK    ' if cond else 'ÉCHEC '} {nom} {detail}")

T = je.TILE
ii, kk = np.mgrid[:T, :T]
g = lambda px, py, s=1.5: np.exp(-((ii - px) ** 2 + (kk - py) ** 2) / (2 * s ** 2))

# 1) decode : deux pics connus, famille et b lus au pixel du pic, position au barycentre 3x3
heat = np.zeros((7, T, T), np.float32); breg = np.zeros((3, T, T), np.float32)
heat[6] = 0.9 * g(30.3, 40.0); heat[2] = 0.6 * g(60.0, 20.6)
breg[:, 30, 40] = [3.6, 0, 0]; breg[:, 60, 21] = [0, 1.5, 0]
d = sorted(en.decode(heat, breg, thr=0.2), key=lambda t: t[0])
check("decode : 2 détections", len(d) == 2, f"(trouvé {len(d)})")
check("decode : familles 6 et 2", [t[2] for t in d] == [6, 2], str([t[2] for t in d]))
check("decode : position à moins de 0,5 px (biais connu du barycentre 3x3 vers le pixel)", abs(d[0][0] - 30.3) < 0.5 and abs(d[1][1] - 20.6) < 0.5,
      f"(vrai 30,30 / 20,60 ; trouvé {d[0][0]:.2f} / {d[1][1]:.2f})")
check("decode : b lu au pixel du pic", np.allclose(d[0][4], [3.6, 0, 0]) and np.allclose(d[1][4], [0, 1.5, 0]))
check("decode : rien sous le seuil", len(en.decode(0.15 * heat / heat.max(), breg, thr=0.2)) == 0)
heat2 = np.zeros_like(heat); heat2[0] = g(40, 40) + g(40, 42.5)          # deux pics à 2,5 px : fenêtre 5x5 -> 1 seul
check("decode : pics à < 2,5 px fusionnés (fenêtre 5x5)", len(en.decode(heat2 / heat2.max(), breg, thr=0.2)) == 1)

# 2) match : appariement hongrois, rayon, périodicité en x
dets = [(1.0, 5.0), (9.0, 5.0)]; labs = [(9.5, 5.0), (0.2, 5.0)]
m = en.match(dets, labs, 2.5)
check("match : bonnes paires", sorted(m) == [(0, 1), (1, 0)], str(m))
check("match : hors rayon refusé", en.match([(0, 0)], [(2.6, 0)], 2.5) == [])
check("match : périodique en x", en.match([(0.5, 0)], [(99.5, 0)], 2.5, periodic_x=100.0) == [(0, 0)])
check("match : une étiquette pour une seule détection", len(en.match([(0, 0), (0.5, 0)], [(0.2, 0)], 2.5)) == 1)

# 3) B1 et B2 sur une carte de deux taches (réglage du module évaluation)

yy, xx = np.meshgrid(np.arange(80), np.arange(200))
N = np.exp(-((xx - 50) ** 2 + (yy - 40) ** 2) / 8) + np.exp(-((xx - 150) ** 2 + (yy - 40) ** 2) / 8)
p1 = sorted(ev.baseline_b1(N)); p2 = sorted(ev.baseline_b2(N))
check("B1 : 2 pics aux bons endroits", len(p1) == 2 and np.allclose(p1, [(50, 40), (150, 40)]), str(p1))
check("B2 : 2 composantes, centroïdes justes", len(p2) == 2 and np.allclose(p2, [(50, 40), (150, 40)], atol=0.05), str(p2))
Nw = np.exp(-((np.minimum(xx, 200 - xx)) ** 2 + (yy - 40) ** 2) / 8)   # tache coupée par le bord périodique
p2w = ev.baseline_b2(Nw)
check("B2 : tache à cheval sur le bord = 1 seule", len(p2w) == 1 and min(p2w[0][0], 200 - p2w[0][0]) < 0.05, str(p2w))

# 4) cibles : pixels positifs de la perte focale (target > 0.99)
rng = np.random.default_rng(0); n_pos = 0; n = 2000
for _ in range(n):
    A = np.zeros((je.MAX_LABELS, 7), np.float32)
    A[0] = [48 + rng.uniform(-0.5, 0.5), 48 + rng.uniform(-0.5, 0.5), 3, 0, 0, 0, 1]
    heat, keep, breg_t, bmask = je.make_targets(A)
    n_pos += int((heat[3] > 0.99).sum() == 1)
check("cibles : exactement un pixel de cœur (H > 0,99) par dislocation", n_pos == n, f"({n_pos}/{n})")
check("cibles : disque b de rayon 2 px = 13 pixels", int(bmask.sum()) == 13, f"({int(bmask.sum())})")

# 5) le miroir du code applique bien alpha' = det(Q) q_i q_j alpha_ij et b' = det(Q) q3 Q b
Tm = rng.normal(size=(9, 4, 4)).astype(np.float32); b0 = np.array([1.0, 2.0, 3.0])
for q in [(-1, 1, 1), (1, -1, 1), (1, 1, -1), (-1, -1, -1)]:
    labs_ = [dict(b=b0.copy())]
    T2 = je._mirror(Tm.copy(), labs_, *q)
    qa, det = np.array(q, float), np.prod(q)
    att = np.array([det * qa[i] * qa[j] for i in range(3) for j in range(3)])[:, None, None] * Tm
    check(f"miroir du code {q}", np.allclose(T2, att) and np.allclose(labs_[0]["b"], det * q[2] * qa * b0))
