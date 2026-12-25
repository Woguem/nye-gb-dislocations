# Vérifications croisées, étape 2 : les tableaux et les chiffres après les relances.
# À lancer depuis revision_article1/ : python3 verif_etape2.py      (lecture seule)
import csv, os, re, collections
import numpy as np

FIG = "redaction/figures_npj/figures_npj"
lire = lambda p: list(csv.DictReader(open(p)))
f = lambda x: float(x) if x not in ("", "nan", None, "--") else np.nan
def check(nom, cond, detail=""):
    print(f"  {'OK    ' if cond else 'ÉCHEC '} {nom} {detail}")

# ------------------------------------------------------------------
print("\nV8 — Le réglage unique est utilisé partout (sorties des relances)")
R = lire("resolution/ensemble/resultats.csv")
mR = {r["methode"] for r in R}
check("résolution : B1_unique, B2_unique, B1+integrale_unique présents", {"B1_unique", "B2_unique", "B1+integrale_unique"} <= mR, f"{sorted(mR)}")
T = lire("pr_tirages/tirages.csv")
mT = {r["methode"] for r in T}
check("tirages : B1_unique, B2_unique présents", {"B1_unique", "B2_unique"} <= mT, f"{sorted(mT)}")
P = lire("pr_tirages/pr.csv")
mP = {r.get("methode", "?") for r in P}
check("courbes PR : B1_unique, B2_unique présents", {"B1_unique", "B2_unique"} <= mP, f"{sorted(mP)}")
if os.path.exists("figures.log"):
    lg = open("figures.log").read()
    check("figures.log : aucun repli sur le réglage re-réglé", "re-réglé utilisé" not in lg and "⚠" not in lg)

# ------------------------------------------------------------------
print("\nV9 — tabS_resolution.tex contre resolution_unique.log (chiffre par chiffre)")
log = open("file_attente_h1/journaux/resolution_ensemble.log").read()
blocs = dict(re.findall(r"\n(TOUTES SÉRIES|stgb110) :.*?\n((?:  r=.*\n)+)", log))
def lignes(txt):
    out = {}
    for l in txt.strip().splitlines():
        m = re.match(r"\s*r=([\d.]+) Å (\S+)\s+F1 ([\d.]+) / ([\d.]+) / ([\d.]+) \(([\d.]+) / ([\d.]+)\)\s+\|\s+famille ([\d.]+) / ([\d.]+)\s+\|Δb\| ([\d.]+) / ([\d.]+)", l)
        if m:
            g = m.groups()
            out[(float(g[0]), g[1])] = [float(x) for x in g[2:]]
    return out
L = {"all": lignes(blocs.get("TOUTES SÉRIES", "")), "[110]": lignes(blocs.get("stgb110", ""))}
tex = open(os.path.join(FIG, "annexes", "tabS_resolution.tex")).read()
n_ok = n_tot = 0
for l in tex.splitlines():
    m = re.match(r"\{(all|\[110\])\} & ([\d.]+)~\\AA, (clean|white 20\\%) &(.*)\\\\", l)
    if not m:
        continue
    ax, r, bruit, reste = m.groups()
    v = [f(x) for x in reste.split("&")]
    lg_ = L[ax].get((float(r), "aucun" if bruit == "clean" else "blanc"))
    if lg_ is None:
        continue
    net, b1u, b2u, b1r, b2r, famN, famS, dbN, dbS = lg_
    attendu = [net, None, max(b1u, b2u), famN, famS, dbN, dbS]          # colonnes : réseau, alpha_i3, simple, familles, |db|
    ok = all(a is None or abs(a - x) < 0.0015 for a, x in zip(attendu, v))
    n_tot += 1; n_ok += ok
    if not ok:
        print("    écart :", ax, r, bruit, "tableau", v, "journal", attendu)
check(f"{n_ok}/{n_tot} lignes identiques au journal", n_tot > 0 and n_ok == n_tot)
print("    NB : la colonne « Simple » du tableau est le meilleur de B1 et B2 (réglage unique) ligne par ligne ; à dire dans la légende.")

# ------------------------------------------------------------------
print("\nV10 — Tableau 1 contre par_joint.csv : nombre de joints de test « avec DXA » et nombre de cœurs")
PJ = [r for r in lire("evaluation/complet/par_joint.csv") if r["methode"] == "reseau" and r["bruit"] == "aucun"]
E = {(r["metal"], r["serie"], r["numero"]): r for r in lire(os.path.join(FIG, "espacements_tous.csv"))}
test_dxa = [r for r in PJ if r["role"] == "test" and r["reference"] == "dxa"]
sans_fiable = [r for r in test_dxa if (r["metal"], r["serie"], r["numero"]) in E
               and int(E[(r["metal"], r["serie"], r["numero"])]["n_dxa_fiables"]) == 0]
print(f"    joints de test avec au moins une ligne DXA : {len(test_dxa)}")
print(f"    dont joints dont TOUTES les lignes DXA sont incertaines : {len(sans_fiable)} -> "
      + ", ".join(f"{r['metal']} {r['serie']} {float(r['angle']):.2f}°" for r in sans_fiable))
print(f"    joints de test avec au moins un cœur DXA fiable : {len(test_dxa) - len(sans_fiable)}  (Tableau 1, somme de test_avec_dxa)")
vpfn = sum(int(r["vp"]) + int(r["fn"]) for r in test_dxa)
fiab = sum(int(E[(r["metal"], r["serie"], r["numero"])]["n_dxa_fiables"]) for r in test_dxa if (r["metal"], r["serie"], r["numero"]) in E)
print(f"    cœurs DXA comptés dans le F1 (TP + FN) : {vpfn} ; cœurs fiables à ±25 Å (Fig. 7) : {fiab}")
diff = [(r, int(r["vp"]) + int(r["fn"]), int(E[(r["metal"], r["serie"], r["numero"])]["n_dxa_fiables"]))
        for r in test_dxa if (r["metal"], r["serie"], r["numero"]) in E
        and int(r["vp"]) + int(r["fn"]) != int(E[(r["metal"], r["serie"], r["numero"])]["n_dxa_fiables"])]
for r, a, b in diff:
    print(f"      différence : {r['metal']} {r['serie']} #{r['numero']} {float(r['angle']):.2f}° : F1 {a}, Fig. 7 {b}")
print("\nFin. Envoie-moi toute la sortie.")
