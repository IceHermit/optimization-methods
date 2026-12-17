"""Ellipsoid method for LP feasibility:  is there an x with  A_i x (rel_i) b_i  and the sign rules?

1. Equalities are removed exactly (fractions). Gaussian elimination either shows they contradict
   each other, or writes every solution as x = x0 + N z. The ellipsoid method needs a feasible set
   with volume, and equalities would squash it flat.
2. Every remaining constraint, including the sign rules, becomes a row  g.z <= h  in z.
3. The method looks for a centre that violates no row by more than eps.

Why the stopping rule can be trusted (in exact arithmetic):
  * If the rows have a common solution, they have one with ||z*|| <= R. With the default R this
    follows from Cramer's rule and Hadamard's inequality applied to the integer-scaled rows [g | h].
  * Every point within rho = eps / max ||g|| of z* violates no row by more than eps, so the ball
    B(z*, rho) lies in the relaxed set and in the starting ball B(0, R + rho).
  * Each cut keeps the whole relaxed set, so every ellipsoid contains B(z*, rho).
  * Each central cut multiplies the volume by less than exp(-1 / (2(d+1))), and a deep cut by even
    less. Once the volume is below that of B(z*, rho) there was no z*: no solution lies within
    distance R of the origin of z-space. A deep cut can also find that the whole ellipsoid violates a
    row, which shows the same thing at once.
The volume is tracked exactly through log det. Floating-point rounding can still flatten the
ellipsoid; the code checks the computed volume against the tracked one and reports a numerical
breakdown instead of a verdict when they disagree.
"""
import json
import math
from collections import deque
from fractions import Fraction as F

SUBS = "₀₁₂₃₄₅₆₇₈₉"
TOL = 0.1          # allowed gap (in ln det) between computed and tracked volume


def _x(j):
    return "x" + "".join(SUBS[int(d)] for d in str(j + 1))


def _eliminate(E, n):
    """Solve the equalities E = [(a, b)] exactly. Returns (x0, N) with every solution x = x0 + N z,
    or None if they contradict each other."""
    M = [list(a) + [b] for a, b in E]
    piv, r = [], 0
    for col in range(n):
        p = next((i for i in range(r, len(M)) if M[i][col] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        M[r] = [v / M[r][col] for v in M[r]]
        for i in range(len(M)):
            if i != r and M[i][col] != 0:
                f = M[i][col]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        piv.append(col)
        r += 1
    if any(all(v == 0 for v in row[:n]) and row[n] != 0 for row in M):
        return None
    free = [j for j in range(n) if j not in piv]
    x0 = [F(0)] * n
    for i, col in enumerate(piv):
        x0[col] = M[i][n]
    N = [[F(0)] * len(free) for _ in range(n)]
    for k, f in enumerate(free):
        N[f][k] = F(1)
        for i, col in enumerate(piv):
            N[col][k] = -M[i][f]
    return x0, N


def _log_radius_bound(rows, d):
    """ln of a radius R such that, if the rows g.z <= h have a common solution, one has ||z|| <= R.

    Some solution solves  B z_S = h_S  for a nonsingular square submatrix B of the rows (a point on
    a minimal face, other coordinates 0). After scaling each row to integers, |det B| >= 1 and
    Hadamard bounds every numerator in Cramer's rule by the product of the row norms of [g | h], so
    every |z_j| <= H and ||z|| <= sqrt(d) H."""
    log_h = 0.0
    for g, h in rows:
        den = 1
        for v in list(g) + [h]:
            den = den * v.denominator // math.gcd(den, v.denominator)
        sq = sum(int(v * den) ** 2 for v in list(g) + [h])
        if sq > 1:
            log_h += 0.5 * math.log(sq)
    return 0.5 * math.log(d) + log_h


def _volume_ok(B, logdet):
    """True while the volume computed from B agrees with the exactly tracked one."""
    n = len(B)
    M = [row[:] for row in B]
    log_abs_det = 0.0
    for col in range(n):                       # Gaussian elimination with partial pivoting
        piv = max(range(col, n), key=lambda i: abs(M[i][col]))
        if M[piv][col] == 0:
            return False
        M[col], M[piv] = M[piv], M[col]
        log_abs_det += math.log(abs(M[col][col]))
        for i in range(col + 1, n):
            f = M[i][col] / M[col][col]
            for j in range(col, n):
                M[i][j] -= f * M[col][j]
    return abs(2 * log_abs_det - logdet) <= TOL


def ellipsoid(A, b, rel=None, sign=None, eps=1e-6, radius=None, deep=False, max_iter=200000, keep=2000):
    A = [[F(v) for v in row] for row in A]
    b = [F(v) for v in b]
    m = len(A)
    n = len(A[0]) if m else len(sign)
    rel = rel or ["<="] * m
    sign = sign or [">="] * n
    eps = float(eps)
    if not eps > 0:
        raise ValueError("The tolerance ε must be positive")
    out = {"n": n, "eps": eps, "deep": deep, "steps": [], "history": [], "iterations": 0}

    # ---- 1. remove equalities exactly --------------------------------------------------------
    E = [(A[i], b[i]) for i in range(m) if rel[i] == "="]
    out["n_eq"] = len(E)
    if E:
        sol = _eliminate(E, n)
        if sol is None:
            out.update(status="infeasible", reason="equalities")
            return out
        x0, N = sol
    else:
        x0, N = [F(0)] * n, [[F(int(i == j)) for j in range(n)] for i in range(n)]
    d = len(N[0]) if N else 0
    out["d"] = d

    # ---- 2. every other constraint becomes g.x <= h, then g.N z <= h - g.x0 -------------------
    xrows = []
    for i in range(m):
        if rel[i] == "<=":
            xrows.append((A[i], b[i], f"constraint {i + 1} (≤)"))
        elif rel[i] == ">=":
            xrows.append(([-v for v in A[i]], -b[i], f"constraint {i + 1} (≥)"))
    for j in range(n):
        if sign[j] != "free":
            e = [F(0)] * n
            e[j] = F(-1) if sign[j] == ">=" else F(1)
            xrows.append((e, F(0), f"{_x(j)} {'≥' if sign[j] == '>=' else '≤'} 0"))
    out["rows"] = [{"g": [float(v) for v in g], "h": float(h), "label": lab} for g, h, lab in xrows]
    zrows = [([sum(g[i] * N[i][k] for i in range(n)) for k in range(d)],
              h - sum(gi * xi for gi, xi in zip(g, x0)), lab) for g, h, lab in xrows]

    def to_x(z):
        return [float(x0[i]) + sum(float(N[i][k]) * z[k] for k in range(d)) for i in range(n)]

    def finish_feasible(z, k):
        """Report the point exactly: x = x0 + N z in fractions, so equalities hold exactly and the
        violation shown is the true one, not one blurred by rounding."""
        zf = [F(v) for v in z]
        x = [x0[i] + sum(N[i][t] * zf[t] for t in range(d)) for i in range(n)]
        viol = F(0)
        for i in range(m):
            lhs = sum(a * xi for a, xi in zip(A[i], x))
            viol = max(viol, {"<=": lhs - b[i], ">=": b[i] - lhs, "=": abs(lhs - b[i])}[rel[i]])
        for j in range(n):
            viol = max(viol, {">=": -x[j], "<=": x[j], "free": F(0)}[sign[j]])
        out.update(status="feasible", x=[float(v) for v in x], max_violation=float(viol), iterations=k)

    def exact_worst(z):
        """Confirm a centre in exact arithmetic before accepting it (large centres lose precision)."""
        zf = [F(v) for v in z]
        best = (None, F(0), 0.0)
        for r, g, h in live:
            gq, hq, _ = zrows[r]
            v = sum(gi * zi for gi, zi in zip(gq, zf)) - hq
            if v > eps and v / F(norms[r]) > best[1]:
                best = (r, v / F(norms[r]), float(v))
        return best

    # A row with no direction reads 0 <= h: decide it directly, there is nothing to cut along.
    for g, h, lab in zrows:
        if all(v == 0 for v in g) and h < 0:
            out.update(status="infeasible", reason="trivial", trivial=lab)
            return out
    live = [(r, [float(v) for v in g], float(h)) for r, (g, h, _) in enumerate(zrows) if any(v != 0 for v in g)]
    if d == 0 or not live:      # the equalities fix x, or nothing is left to violate
        finish_feasible([0.0] * d, 0)
        out["reason"] = "direct"
        return out
    norms = {r: math.sqrt(sum(v * v for v in g)) for r, g, _ in live}
    labels = [lab for _, _, lab in zrows]

    # ---- 3. the ellipsoid method in z-space ---------------------------------------------------
    # z is the free coordinates of x (N has an identity row for each), so ||z|| <= ||x|| and the
    # bound for the original system also works. Use whichever bound is smaller.
    orig = [(A[i], b[i]) for i in range(m)] + [([F(int(i == j)) for i in range(n)], F(0)) for j in range(n)]
    log_r_auto = min(_log_radius_bound([(g, h) for g, h, _ in zrows], d), _log_radius_bound(orig, n))
    out["log10_R_auto"] = log_r_auto / math.log(10)
    if radius in (None, "", "auto"):
        log_r, out["R_auto"] = log_r_auto, True
    else:
        radius = float(radius)
        if not radius > 0:
            raise ValueError("The search radius R must be positive")
        log_r, out["R_auto"] = math.log(radius), False
    out["capped"] = log_r > math.log(1e100)          # keep R^2 well inside floating-point range
    log_r = min(log_r, math.log(1e100))
    R = math.exp(log_r)
    rho = eps / max(norms.values())
    out.update(R=R, log10_R=log_r / math.log(10), rho=rho)

    # E = {c + B u : ||u|| <= 1}, so P = B B^T. Updating B instead of P keeps g^T P g = ||B^T g||^2
    # a sum of squares, which is far more robust to rounding.
    r0 = R + rho
    c = [0.0] * d
    B = [[r0 if i == j else 0.0 for j in range(d)] for i in range(d)]
    logdet = 2 * d * math.log(r0)                     # log det P, tracked exactly
    log_target = 2 * d * math.log(rho)                # log det of the ball B(z*, rho)

    def shrink(alpha):
        """log det P_new - log det P for a cut at depth alpha (0 = through the centre)."""
        if d == 1:
            return 2 * math.log((1 - alpha) / 2)
        return d * math.log(d * d * (1 - alpha * alpha) / (d * d - 1.0)) \
            + math.log((d - 1.0) * (1 - alpha) / ((d + 1.0) * (1 + alpha)))

    out["iteration_bound"] = math.ceil((logdet - log_target) / -shrink(0.0))
    plot = n == 2 and d == 2 and not E               # the plot shows the ellipsoids in the x-plane
    head, tail, history = [], deque(maxlen=20), []   # step table: first 60 rows and the last 20

    def record(k, cut, viol):
        row = {"k": k, "c": to_x(c), "cut": None if cut is None else labels[cut],
               "viol": viol, "log10_vol": 0.5 * logdet / math.log(10)}
        (head if len(head) < 60 else tail).append(row)
        if plot and len(history) < keep:
            P = [[sum(B[i][t] * B[j][t] for t in range(2)) for j in range(2)] for i in range(2)]
            history.append([c[0], c[1], P[0][0], P[0][1], P[1][1], cut])

    k = 0
    while True:
        worst, worst_score, worst_v = None, 0.0, 0.0
        for r, g, h in live:           # most violated row, measured as distance from the centre
            v = sum(gi * ci for gi, ci in zip(g, c)) - h
            if v > eps and v / norms[r] > worst_score:
                worst, worst_score, worst_v = r, v / norms[r], v
        if worst is None:
            worst, _, worst_v = exact_worst(c)
        record(k, worst, worst_v)
        if worst is None:
            finish_feasible(c, k)
            break
        if (logdet < log_target or k % 20 == 0) and not _volume_ok(B, logdet):
            out.update(status="numerical", iterations=k)
            break
        if logdet < log_target:
            out.update(status="infeasible", reason="volume", iterations=k)
            break
        if k >= max_iter:
            out.update(status="iteration_limit", iterations=k)
            break
        g, h = next((gg, hh) for r, gg, hh in live if r == worst)
        Btg = [sum(B[i][j] * g[i] for i in range(d)) for j in range(d)]       # B^T g
        s = math.sqrt(sum(v * v for v in Btg))                                # sqrt(g^T P g)
        if not (s > 0 and math.isfinite(s)):
            out.update(status="numerical", iterations=k)
            break
        p = [v / s for v in Btg]
        Bp = [sum(B[i][j] * p[j] for j in range(d)) for i in range(d)]       # P g / sqrt(g^T P g)
        # A central cut keeps {g.z <= g.c}. A deep cut keeps only {g.z <= h + eps}, which still holds
        # every point the method looks for; alpha in (0, 1] says how far past the centre it lies.
        alpha = min(1.0, (sum(gi * ci for gi, ci in zip(g, c)) - h - eps) / s) if deep else 0.0
        if alpha >= 1.0:               # the whole ellipsoid violates this row
            if not _volume_ok(B, logdet):
                out.update(status="numerical", iterations=k)
            else:
                out.update(status="infeasible", reason="outside", iterations=k, cut=labels[worst])
            break
        c = [ci - (1 + d * alpha) / (d + 1) * v for ci, v in zip(c, Bp)]
        if d == 1:                     # the "ellipsoid" is an interval; keep the part that remains
            B = [[B[0][0] * (1 - alpha) / 2]]
        else:
            f = d * math.sqrt((1 - alpha * alpha) / (d * d - 1.0))
            t = math.sqrt((d - 1.0) * (1 - alpha) / ((d + 1.0) * (1 + alpha))) - 1.0
            B = [[f * (B[i][j] + t * Bp[i] * p[j]) for j in range(d)] for i in range(d)]
        logdet += shrink(alpha)
        k += 1

    skipped = k + 1 - len(head) - len(tail)
    out["steps"] = head + ([{"gap": skipped}] if skipped > 0 else []) + list(tail)
    out["history"] = history
    return out


def ellipsoid_json(payload):
    """Entry point for the web page: JSON in, JSON out."""
    try:
        p = json.loads(payload)
        return json.dumps(ellipsoid(p["A"], p["b"], p.get("rel"), p.get("sign"),
                                    p.get("eps", 1e-6), p.get("radius"), bool(p.get("deep"))))
    except Exception as e:  # bad input such as "abc"
        return json.dumps({"status": "error", "message": str(e)})


if __name__ == "__main__":
    r = ellipsoid([[1, 1], [1, 3], [1, 0]], [4, 6, 3], rel=[">=", "<=", "<="])
    print(r["status"], [round(v, 4) for v in r["x"]], r["iterations"], "iterations")
    r = ellipsoid([[1, 1], [1, 1]], [1, 3], rel=["<=", ">="])
    print(r["status"], r.get("reason"), r["iterations"], "iterations, bound", r["iteration_bound"])
