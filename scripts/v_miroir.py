# Vérification indépendante de la règle des miroirs : on construit le champ de déplacement d'une dislocation
# mixte (isotrope), on le reflète, on recalcule le tenseur de Nye par différences finies, et on compare
# à alpha' = det(Q) Q alpha Q et à b' = det(Q) q3 Q b. Aucun module du projet n'est utilisé.
import numpy as np
h, n, nu, r0 = 0.1, 400, 0.33, 0.8
x = (np.arange(n) - (n - 1) / 2) * h               # grille symétrique, sans point en 0
X, Y = np.meshgrid(x, x, indexing="ij")
b = np.array([0.7, -0.4, 1.1])                       # bx, by (coin), bz (vis)

def u_field(X, Y):
    r2 = X ** 2 + Y ** 2 + 1e-12
    e = np.exp(1j * np.arctan2(Y, X))                 # angle stocké sans coupure
    s = 1 - np.exp(-r2 / r0 ** 2)                     # cœur régularisé
    ux_reg = b[0] / (2 * np.pi) * (X * Y / (2 * (1 - nu) * r2)) - b[1] / (2 * np.pi) * ((1 - 2 * nu) / (4 * (1 - nu)) * np.log(r2) + (Y ** 2 - X ** 2) / (4 * (1 - nu) * r2))
    uy_reg = -b[0] / (2 * np.pi) * ((1 - 2 * nu) / (4 * (1 - nu)) * np.log(r2) + (X ** 2 - Y ** 2) / (4 * (1 - nu) * r2)) + b[1] / (2 * np.pi) * (-X * Y / (2 * (1 - nu) * r2))
    return e, s, (ux_reg, uy_reg)

def beta(X, Y, Qd=(1, 1, 1)):
    """beta[i, j] = d u'_i / d x_j avec u'(x) = Q u(Q x), calculé par différences finies."""
    q = np.array(Qd, float)
    e, s, (ux, uy) = u_field(q[0] * X, q[1] * Y)
    dth = [np.imag(np.conj(e) * np.gradient(e, h, axis=a)) for a in (0, 1)]   # gradient de l'angle sans saut
    B = np.zeros((3, 3) + X.shape)
    angle_part = [b[0] / (2 * np.pi), b[1] / (2 * np.pi), b[2] / (2 * np.pi)]
    reg = [ux, uy, np.zeros_like(ux)]
    for i in range(3):
        for j in range(2):
            B[i, j] = q[i] * s * (angle_part[i] * dth[j] + np.gradient(reg[i], h, axis=j))
    return B

def nye(B):
    """alpha[i, k] = eps_{kjl} d_j beta[i, l] (d_z = 0) : alpha[i,3] = d_x beta[i,y] - d_y beta[i,x]."""
    A = np.zeros_like(B)
    d = lambda f, j: np.gradient(f, h, axis=j) if j < 2 else 0 * f
    eps = np.zeros((3, 3, 3)); eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1; eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1
    for i in range(3):
        for k in range(3):
            A[i, k] = sum(eps[k, j, l] * d(B[i, l], j) for j in range(3) for l in range(3) if eps[k, j, l])
    return A

disc = X ** 2 + Y ** 2 < 6 ** 2
A0 = nye(beta(X, Y))
b0 = A0[:, 2][:, disc].sum(axis=1) * h * h
print("b imposé           :", b, "\nb = ∫alpha_i3 dS   :", b0.round(3))
pire = 0
for Qd in [(-1, 1, 1), (1, -1, 1), (1, 1, -1), (-1, -1, 1), (-1, 1, -1), (-1, -1, -1)]:
    q = np.array(Qd, float); det = q.prod()
    A1 = nye(beta(X, Y, Qd))                                       # Nye recalculé sur le champ reflété
    Aq = A0[:, :, ::int(q[0]), ::int(q[1])]                        # alpha(Q x) sur la grille
    rule = det * q[:, None, None, None] * q[None, :, None, None] * Aq.reshape(3, 3, n, n)
    err = np.abs(A1 - rule).max() / np.abs(A0).max()
    b1 = A1[:, 2][:, disc].sum(axis=1) * h * h
    print(f"Q = diag{Qd}: écart alpha' / règle = {err:.1e} ; b' intégré = {b1.round(3)} ; det·q3·Q·b = {(det * q[2] * q * b0).round(3)}")
    pire = max(pire, err, np.abs(b1 - det * q[2] * q * b0).max())
    if Qd == (-1, 1, 1):                                           # contrôle négatif : sans det(Q), la règle doit échouer
        print(f"   contrôle négatif (sans det Q) : écart = {np.abs(A1 - rule / det).max() / np.abs(A0).max():.1e}  (doit être grand)")
print("RÉSULTAT :", "règle vérifiée" if pire < 1e-6 else f"ÉCART {pire:.2e}")
