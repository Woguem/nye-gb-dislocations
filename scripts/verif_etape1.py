# Vérifications croisées, étape 1 : on recalcule, par un autre chemin que figures_article.py, les chiffres des Fig. 7 et 8
# et ceux du texte. À lancer depuis revision_article1/ : python3 verif_etape1.py
# Ce script ne lit que des fichiers de résultats ; il n'écrit rien.
import csv, os, collections
import numpy as np

FIG = "redaction/figures_npj/figures_npj"
lire = lambda p: list(csv.DictReader(open(p)))
f = lambda x: float(x) if x not in ("", "nan", None) else np.nan
def check(nom, cond, detail=""):
    print(f"  {'OK    ' if cond else 'ÉCHEC '} {nom} {detail}")

# ------------------------------------------------------------------
print("\nV3 — F1 du réseau recalculé joint par joint (par_joint.csv), sans passer par resume.csv")
P = lire("evaluation/complet/par_joint.csv")
T = [r for r in P if r["role"] == "test" and r["reference"] == "dxa" and r["bruit"] == "aucun" and r["methode"] == "reseau"]
tp, fp, fn = (sum(int(r[k]) for r in T) for k in ("vp", "fp", "fn"))
F1 = 2 * tp / (2 * tp + fp + fn)
check("53 joints de test avec DXA", len(T) == 53, f"(trouvé {len(T)})")
check("157 dislocations DXA", tp + fn == 157, f"(trouvé {tp + fn})")
check("F1 = 0,852 (texte)", abs(F1 - 0.852) < 0.001, f"(recalculé {F1:.4f} ; TP {tp}, FP {fp}, FN {fn})")
R = [r for r in lire("evaluation/complet/resume.csv") if r.get("methode") == "reseau" and r.get("bruit") == "aucun"
     and r.get("role") == "test" and r.get("serie", "") == ""]
if R:
    fr = [f(r.get("f1")) for r in R if np.isfinite(f(r.get("f1")))]
    check("même F1 que resume.csv", any(abs(x - F1) < 1e-3 for x in fr), f"(resume.csv : {fr})")

# ------------------------------------------------------------------
print("\nV4 — Comptes du jeu de données et domaine de validité (par_joint.csv)")
J = [r for r in P if r["methode"] == "reseau" and r["bruit"] == "aucun"]
c = collections.Counter((r["role"], r["reference"]) for r in J)
print("   ", dict(c))
check("136 joints au total", len(J) == 136, f"(trouvé {len(J)})")
check("15 gabarits", sum(v for (ro, _), v in c.items() if ro == "gabarit") == 15)
check("15 hors domaine", sum(v for (ro, _), v in c.items() if ro == "nye_invalide") == 15)
for m, lo in (("Al", 70.53), ("Cu", 77.89)):
    a = sorted(f(r["angle"]) for r in J if r["role"] == "nye_invalide" and r["metal"] == m)
    check(f"{m} hors domaine de {lo}° à 109.47°", a and abs(a[0] - lo) < 0.01 and abs(a[-1] - 109.47) < 0.01, f"(trouvé {a[0]}–{a[-1]})")

# ------------------------------------------------------------------
print("\nV5 — Frank–Bilby recalculé à la main pour chaque joint (espacements_tous.csv), avec une table de références écrite ici")
E = lire(os.path.join(FIG, "espacements_tous.csv"))
s2, s3, s6 = np.sqrt(2), np.sqrt(3), np.sqrt(6)
REF = {"stgb001": [(0, 1.0), (90, 1 / s2)], "stgb111": [(0, 1 / s2), (60, 1 / s6)],
       "stgb110": [(0, 0.25), (70.53, 1 / s6), (109.47, 1 / s3), (180, 1 / s2)]}   # (θ0, |b|/a)
bad = 0
for r in E:
    th, a, lx = f(r["angle"]), f(r["alat"]), f(r["lx_A"])
    t0, ba = min(REF[r["serie"]], key=lambda q: abs(th - q[0]))
    d = abs(th - t0)
    N = lx * 2 * np.sin(np.radians(d) / 2) / (ba * a) if d > 0.01 else 0.0
    if abs(N - f(r["N_reference_proche"])) > 0.02 or abs(2 * np.sin(np.radians(d) / 2) - f(r["contenu_ref_proche"])) > 1e-3:
        bad += 1
        print("    écart :", r["metal"], r["serie"], r["numero"], th, N, r["N_reference_proche"])
check(f"N attendu et contenu de Frank identiques pour les {len(E)} joints", bad == 0)
check("121 joints tracés (gabarits exclus)", len(E) == 121, f"(trouvé {len(E)})")
check("aucun gabarit dans le tableau", all(r["role"] != "gabarit" for r in E))
r = [r for r in E if r["metal"] == "Al" and r["serie"] == "stgb110" and abs(f(r["angle"]) - 121.01) < 0.01][0]
D_main = (4.05 / s3) / (2 * np.sin(np.radians(121.01 - 109.47) / 2))
check("calcul à la main : Al [110] 121,01°, a/3⟨111⟩ sur la macle → D = 11,63 Å = D DXA", abs(D_main - f(r["D_dxa_A"])) < 0.05,
      f"(main {D_main:.2f}, DXA {r['D_dxa_A']})")

# ------------------------------------------------------------------
print("\nV6 — Accord Cu–Al recalculé indépendamment (espacements_tous.csv)")
idx = {(r["metal"], r["serie"], r["numero"]): r for r in E}
for s in ("stgb001", "stgb110", "stgb111"):
    pp = [(idx[("Cu", s, n)], idx[("Al", s, n)]) for (m, s_, n) in idx if m == "Cu" and s_ == s and ("Al", s, n) in idx]
    pp = [(c_, a_) for c_, a_ in pp if abs(f(c_["angle"]) - f(a_["angle"])) < 0.01]
    same = np.mean([c_["n_pred"] == a_["n_pred"] for c_, a_ in pp])
    print(f"    {s} : {len(pp)} paires, même nombre prédit {100 * same:.1f} %")

# ------------------------------------------------------------------
print("\nV7 — Énergies atomistiques : recalculées contre les valeurs publiées par Tschopp (energies_joints.csv)")
G = lire("energie_atomes/energies_joints.csv")
rap = np.array([f(r["rapport"]) for r in G if np.isfinite(f(r.get("rapport")))])
if len(rap):
    check("γ recalculé = γ Tschopp à 2 % près pour tous les joints", bool(np.all(np.abs(rap - 1) < 0.02)),
          f"(rapport min {rap.min():.4f}, max {rap.max():.4f}, n = {len(rap)})")
else:
    print("    colonne « rapport » absente ou vide : vérification impossible")
for m in ("Cu", "Al"):
    tw = [f(r["gamma_calcule"]) for r in G if r["metal"] == m and r["serie"] == "stgb110" and abs(f(r["angle"]) - 109.47) < 0.05]
    if tw:
        print(f"    {m} : macle cohérente Σ3 (111), γ = {tw[0]:.1f} mJ/m²  (à comparer à la littérature du potentiel EAM utilisé)")
print("\nFin. Envoie-moi toute la sortie.")
