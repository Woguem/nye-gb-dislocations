"""
Révision article 1 -- Entraînement du nouveau réseau (U-Net) : détection par famille + vecteur de Burgers.

Entrée  : tuiles 9 canaux (alpha_ij signés, échelle fixe) générées à la volée par jeu_entrainement.py
          (gabarits seulement) ; validation fixe : jeu_entrainement/validation.npz
Sorties : 7 cartes de probabilité (une par famille) + 3 cartes b (Å, repère de la carte)

Fichiers écrits dans revision_article1/modeles/ :
  unet_<nom>.pt              meilleur modèle (F1 de validation), avec sa configuration
  historique_<nom>.csv       pertes et métriques à chaque époque

Usage (depuis revision_article1/) :
  python3 -u entrainement.py --essai                      vérification rapide (2 époques, ~1 min)
  python3 -u entrainement.py --graine 0                   un membre de l'ensemble (répéter graines 0..4)
  python3 -u entrainement.py --graine 0 --canaux 3        ablation : alpha_i3 seulement
  python3 -u entrainement.py --graine 0 --sans-paires     ablation : sans paires serrées synthétiques
  ... --threads 3 --workers 1                             plusieurs entraînements en parallèle sur un même CPU
"""
import argparse
import csv
import json
import os
import time

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment

import jeu_entrainement as je

OUT = os.path.join(je.REV, "modeles")
NF = len(je.FAMILIES)
CH3 = [2, 5, 8]                 # M13, M23, M33
PEAK_THR = 0.3
PEAK_WIN = 5                    # px : fenêtre de non-maximum (2,5 Å)
MATCH_R = 2.5                   # Å : rayon d'appariement détection / étiquette
EDGE = 4                        # px : bord de tuile exclu des métriques


# ============================================================
# Décodage et métriques (numpy : aussi utilisés par l'évaluation sur la base de Tschopp)
# ============================================================
def decode(heat, breg, thr=None, win=PEAK_WIN):
    """heat (7, H, W) probabilités, breg (3, H, W) -> liste (px, py, famille, score, b)."""
    thr = PEAK_THR if thr is None else thr
    P = heat.max(axis=0)
    fam = heat.argmax(axis=0)
    peaks = (P == maximum_filter(P, size=win, mode="constant")) & (P > thr)
    out = []
    H, W = P.shape
    for i, k in zip(*np.nonzero(peaks)):
        i0, i1, k0, k1 = max(i - 1, 0), min(i + 2, H), max(k - 1, 0), min(k + 2, W)
        w = P[i0:i1, k0:k1]
        ii, kk = np.mgrid[i0:i1, k0:k1]
        px, py = float((w * ii).sum() / w.sum()), float((w * kk).sum() / w.sum())
        out.append((px, py, int(fam[i, k]), float(P[i, k]), breg[:, i, k].astype(float)))
    return out


def match(dets, labs, r_px, periodic_x=None):
    """Appariement hongrois dans un rayon r_px. labs : liste (px, py, famille, b). Renvoie [(i_det, i_lab)]."""
    if not dets or not labs:
        return []
    D = np.array([[d[0], d[1]] for d in dets])
    L = np.array([[l[0], l[1]] for l in labs])
    dx = D[:, None, 0] - L[None, :, 0]
    if periodic_x:
        dx = (dx + periodic_x / 2) % periodic_x - periodic_x / 2
    C = np.hypot(dx, D[:, None, 1] - L[None, :, 1])
    r, c = linear_sum_assignment(np.where(C <= r_px, C, 1e6))
    return [(i, k) for i, k in zip(r, c) if C[i, k] <= r_px]


def tile_metrics(dets, A, pix=je.PIX):
    """Métriques d'une tuile. A = labels_array. Les étiquettes non fiables ne comptent ni en vrai ni en faux."""
    T = je.TILE
    inside = lambda x, y: EDGE <= x < T - EDGE and EDGE <= y < T - EDGE
    good = [(a[0], a[1], int(a[2]), a[3:6]) for a in A if a[6] > 0.5 and a[2] >= 0]
    bad = [(a[0], a[1]) for a in A if a[6] > 0.5 and a[2] < 0]
    # une détection près d'une étiquette non fiable est ignorée
    dets = [d for d in dets if not any(np.hypot(d[0] - x, d[1] - y) <= je.IGNORE_R / pix for x, y in bad)]
    m = match(dets, good, MATCH_R / pix)
    md, ml = {i for i, _ in m}, {k for _, k in m}
    tp = sum(1 for i, k in m if inside(good[k][0], good[k][1]))
    fn = sum(1 for k, g in enumerate(good) if k not in ml and inside(g[0], g[1]))
    fp = sum(1 for i, d in enumerate(dets) if i not in md and inside(d[0], d[1]))
    fam_ok = sum(1 for i, k in m if inside(good[k][0], good[k][1]) and dets[i][2] == good[k][2])
    derr = [np.hypot(dets[i][0] - good[k][0], dets[i][1] - good[k][1]) * pix for i, k in m if inside(good[k][0], good[k][1])]
    berr = [float(np.linalg.norm(dets[i][4] - good[k][3])) for i, k in m if inside(good[k][0], good[k][1])]
    return dict(tp=tp, fp=fp, fn=fn, fam_ok=fam_ok, derr=derr, berr=berr)


def summarize(ms):
    tp, fp, fn = (sum(m[k] for m in ms) for k in ("tp", "fp", "fn"))
    fo = sum(m["fam_ok"] for m in ms)
    d = np.concatenate([m["derr"] for m in ms]) if tp else np.array([np.nan])
    b = np.concatenate([m["berr"] for m in ms]) if tp else np.array([np.nan])
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return dict(precision=p, rappel=r, f1=2 * p * r / (p + r) if p + r else 0.0, famille=fo / tp if tp else 0.0,
                erreur_position_A=float(np.median(d)), erreur_b_A=float(np.median(b)), tp=tp, fp=fp, fn=fn)


# ============================================================
# Réseau et données (torch)
# ============================================================
def build(torch_mods):
    torch, nn, F = torch_mods

    class Block(nn.Module):
        def __init__(self, i, o):
            super().__init__()
            self.f = nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                                   nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())

        def forward(self, x):
            return self.f(x)

    class UNet(nn.Module):
        """U-Net à 3 niveaux (96 -> 48 -> 24 -> 12) ; têtes : 7 familles (logits) et b (3 composantes, Å)."""

        def __init__(self, cin, base=32):
            super().__init__()
            c = [base, 2 * base, 4 * base, 8 * base]
            self.e0, self.e1, self.e2, self.e3 = Block(cin, c[0]), Block(c[0], c[1]), Block(c[1], c[2]), Block(c[2], c[3])
            self.u2, self.d2 = nn.ConvTranspose2d(c[3], c[2], 2, 2), Block(2 * c[2], c[2])
            self.u1, self.d1 = nn.ConvTranspose2d(c[2], c[1], 2, 2), Block(2 * c[1], c[1])
            self.u0, self.d0 = nn.ConvTranspose2d(c[1], c[0], 2, 2), Block(2 * c[0], c[0])
            self.heat = nn.Conv2d(c[0], NF, 1)
            self.b = nn.Conv2d(c[0], 3, 1)
            nn.init.constant_(self.heat.bias, -4.0)          # prior faible : la plupart des pixels sont vides

        def forward(self, x):
            x0 = self.e0(x)
            x1 = self.e1(F.max_pool2d(x0, 2))
            x2 = self.e2(F.max_pool2d(x1, 2))
            x3 = self.e3(F.max_pool2d(x2, 2))
            y = self.d2(torch.cat([self.u2(x3), x2], 1))
            y = self.d1(torch.cat([self.u1(y), x1], 1))
            y = self.d0(torch.cat([self.u0(y), x0], 1))
            return self.heat(y), self.b(y)

    class Tiles(torch.utils.data.IterableDataset):
        def __init__(self, bank, n, seed, epoch, channels, paste):
            self.bank, self.n, self.seed, self.epoch, self.ch, self.paste = bank, n, seed, epoch, channels, paste

        def __iter__(self):
            wi = torch.utils.data.get_worker_info()
            wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
            rng = np.random.default_rng([self.seed, self.epoch, wid])
            for _ in range(self.n // nw):
                T, labs, _ = je.sample_tile(self.bank, rng, paste=self.paste)
                A = je.labels_array(labs)
                h, keep, b, bm = je.make_targets(A)
                yield (torch.from_numpy(T[self.ch]), torch.from_numpy(h), torch.from_numpy(keep),
                       torch.from_numpy(b), torch.from_numpy(bm))

    return UNet, Tiles


def heat_loss(torch, logits, target, keep, alpha=2.0, beta=4.0):
    """Perte focale « CenterNet » (pénalité réduite près des centres), pixels ignorés exclus."""
    p = torch.sigmoid(logits).clamp(1e-5, 1 - 1e-5)
    pos = (target > 0.99).float()
    k = keep[:, None]
    lp = -((1 - p) ** alpha) * torch.log(p) * pos
    ln = -((1 - target) ** beta) * (p ** alpha) * torch.log(1 - p) * (1 - pos)
    n = (pos * k).sum().clamp(min=1.0)
    return ((lp + ln) * k).sum() / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--canaux", type=int, choices=(9, 3), default=9)
    ap.add_argument("--sans-paires", action="store_true")
    ap.add_argument("--epoques", type=int, default=80)
    ap.add_argument("--tuiles", type=int, default=4096, help="tuiles par époque")
    ap.add_argument("--lot", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lambda-b", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=0, help="threads de calcul torch (0 = défaut) ; "
                    "à fixer quand plusieurs entraînements tournent en parallèle")
    ap.add_argument("--essai", action="store_true")
    a = ap.parse_args()
    if a.essai:
        a.epoques, a.tuiles, a.workers = 2, 128, 0

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.graine)
    np.random.seed(a.graine)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    UNet, Tiles = build((torch, nn, F))

    ch = list(range(9)) if a.canaux == 9 else CH3
    name = f"c{a.canaux}{'_sanspaires' if a.sans_paires else ''}_g{a.graine}" + ("_essai" if a.essai else "")
    os.makedirs(OUT, exist_ok=True)
    bank = je.TemplateBank()
    val = np.load(os.path.join(je.OUT, "validation.npz"))
    Xv = torch.from_numpy(val["X"].astype(np.float32)[:, ch])
    Lv = val["labels"]
    if a.essai:
        Xv, Lv = Xv[:64], Lv[:64]

    net = UNet(len(ch), a.base).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epoques * max(1, a.tuiles // a.lot)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    print(f"[{name}] appareil={dev}  paramètres={sum(p.numel() for p in net.parameters()) / 1e6:.2f} M  "
          f"gabarits={len(bank.joints)}  validation={len(Xv)} tuiles", flush=True)

    hist, best = [], -1.0
    for ep in range(a.epoques):
        t0 = time.time()
        net.train()
        dl = torch.utils.data.DataLoader(Tiles(bank, a.tuiles, a.graine, ep, ch, not a.sans_paires),
                                         batch_size=a.lot, num_workers=a.workers)
        lh = lb = nb = 0.0
        for x, h, keep, b, bm in dl:
            x, h, keep, b, bm = (t.to(dev) for t in (x, h, keep, b, bm))
            hl, bp = net(x)
            l1 = heat_loss(torch, hl, h, keep)
            l2 = (F.smooth_l1_loss(bp, b, reduction="none").sum(1) * bm).sum() / bm.sum().clamp(min=1.0)
            loss = l1 + a.lambda_b * l2
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            if sched.last_epoch < steps - 1:
                sched.step()
            lh, lb, nb = lh + l1.item(), lb + l2.item(), nb + 1

        net.eval()
        ms = []
        with torch.no_grad():
            for i in range(0, len(Xv), 64):
                hl, bp = net(Xv[i:i + 64].to(dev))
                H, B = torch.sigmoid(hl).cpu().numpy(), bp.cpu().numpy()
                for k in range(len(H)):
                    ms.append(tile_metrics(decode(H[k], B[k]), Lv[i + k]))
        s = summarize(ms)
        row = dict(epoque=ep + 1, perte_heat=lh / max(nb, 1), perte_b=lb / max(nb, 1), **s, duree_s=time.time() - t0)
        hist.append(row)
        flag = ""
        if s["f1"] > best:
            best = s["f1"]
            torch.save(dict(etat=net.state_dict(), config=dict(vars(a), canaux_idx=ch, familles=je.FAMILIES,
                                                               echelle=bank.scale, base=a.base, nom=name,
                                                               pic_entier=je.PIC_ENTIER),
                            epoque=ep + 1, validation=s), os.path.join(OUT, f"unet_{name}.pt"))
            flag = "  *"
        print(f"[{name}] ép {ep + 1:3d}/{a.epoques}  perte heat={row['perte_heat']:.4f} b={row['perte_b']:.4f} | "
              f"P={s['precision']:.3f} R={s['rappel']:.3f} F1={s['f1']:.3f} famille={s['famille']:.3f} "
              f"pos={s['erreur_position_A']:.2f} Å |Δb|={s['erreur_b_A']:.2f} Å | {row['duree_s']:.0f} s{flag}", flush=True)
        with open(os.path.join(OUT, f"historique_{name}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(hist[0]))
            w.writeheader()
            w.writerows(hist)
    print(f"[{name}] meilleur F1 de validation = {best:.3f} -> {os.path.join(OUT, f'unet_{name}.pt')}")
    # Seuil de détection choisi sur la VALIDATION (tuiles des gabarits), jamais sur le test.
    # En cas d'erreur, le modèle reste utilisable (seuil 0,30 par défaut) : l'entraînement n'est pas perdu.
    try:
        path = os.path.join(OUT, f"unet_{name}.pt")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["etat"])
        net.eval()
        Hs, Bs = [], []
        with torch.no_grad():
            for i in range(0, len(Xv), 64):
                hl, bp = net(Xv[i:i + 64].to(dev))
                Hs.append(torch.sigmoid(hl).cpu().numpy())
                Bs.append(bp.cpu().numpy())
        Hs, Bs = np.concatenate(Hs), np.concatenate(Bs)
        scores = {}
        for t in np.round(np.arange(0.10, 0.76, 0.05), 2):
            scores[float(t)] = summarize([tile_metrics(decode(Hs[k], Bs[k], thr=float(t)), Lv[k]) for k in range(len(Hs))])["f1"]
        thr = max(scores, key=scores.get)
        ck["config"]["seuil"] = thr
        ck["validation_seuils"] = scores
        torch.save(ck, path)
        print(f"[{name}] seuil de détection choisi sur la validation : {thr:.2f} (F1 {scores[thr]:.3f} ; à 0,30 : "
              f"{scores.get(0.3, float('nan')):.3f})")
    except Exception as e:                      # noqa: BLE001
        print(f"[{name}] ATTENTION : choix du seuil impossible ({e!r}) ; le seuil 0,30 sera utilisé")


if __name__ == "__main__":
    main()
