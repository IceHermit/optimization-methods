"""Convex optimization by gradient descent:   min f(x)  s.t.  g_i(x) <= 0,  x in R^n.

Every function is a sum of terms from four convex families (t = a.x + b is an affine form):
    const   c                     any c
    lin     a.x + b               any a, b
    poly    p(a.x + b)            p of even degree with p''(t) >= 0 for all t (checked exactly)
    exp     c * exp(a.x + b)      c >= 0
Each family is convex (a convex function of an affine form is convex), and sums of convex
functions are convex, so f and every g_i are convex and the feasible set is convex.

Method
  * No constraints: gradient descent. Step sizes come from Barzilai-Borwein (default) or a
    backtracking (Armijo) line search; see _gd.
  * Constraints: log-barrier method. For t = t0, mu t0, mu^2 t0, ... gradient descent minimizes
        phi_t(x) = t f(x) - sum_i log(-g_i(x))
    from the previous minimizer. lambda_i = -1 / (t g_i(x)) estimates the KKT multipliers, and at an
    exact minimizer of phi_t the duality gap is m / t, so stopping once m / t <= tol gives a
    point within about tol of optimal. Each centring stops when
    ||grad f + sum lambda_i grad g_i|| <= tol, so the KKT conditions hold to within tol.
  * Phase I (when the start is not strictly feasible): the same method minimizes s subject to
    g_i(x) <= s and stops as soon as every g_i(x) < 0. If s cannot go below 0, the constraints
    have no strictly feasible point.
Works in CPython and in the browser via Pyodide.
"""
import json
import math
from fractions import Fraction as F

# ---------------------------------------------------------------------------------------------
# Exact convexity test for one-variable polynomials (coefficients low degree -> high degree)
# ---------------------------------------------------------------------------------------------


def _trim(p):
    p = list(p)
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p


def _deriv(p):
    return _trim([k * p[k] for k in range(1, len(p))] or [F(0)])


def _is_zero(p):
    return all(v == 0 for v in p)


def _divmod(a, b):
    a, b = _trim(a), _trim(b)
    if len(a) < len(b):
        return [F(0)], a
    q, r = [F(0)] * (len(a) - len(b) + 1), a[:]
    for k in range(len(a) - len(b), -1, -1):        # long division, highest term first
        f = r[k + len(b) - 1] / b[-1]
        q[k] = f
        for i in range(len(b)):
            r[i + k] -= f * b[i]
    return _trim(q), _trim(r[:len(b) - 1] or [F(0)])


def _monic(p):
    return [v / p[-1] for v in p]


def _gcd(a, b):
    a, b = _trim(a), _trim(b)
    while not _is_zero(b):
        a, b = b, _divmod(a, b)[1]
    return _monic(a)


def _sub(a, b):
    n = max(len(a), len(b))
    return _trim([(a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0) for i in range(n)])


def _real_roots(p):
    """Number of distinct real roots, by Sturm's theorem."""
    p = _trim(p)
    if len(p) <= 1:
        return 0
    seq = [p, _deriv(p)]
    while len(seq[-1]) > 1 or seq[-1][0] != 0:
        r = _divmod(seq[-2], seq[-1])[1]
        if _is_zero(r):
            break
        seq.append([-v for v in r])

    def changes(at_plus):
        signs = []
        for s in seq:
            lead = s[-1]
            sg = (1 if lead > 0 else -1) * (1 if at_plus or (len(s) - 1) % 2 == 0 else -1)
            signs.append(sg)
        return sum(1 for u, v in zip(signs, signs[1:]) if u != v)

    return changes(False) - changes(True)


def _odd_multiplicity_real_root(q):
    """True if q has a real root of odd multiplicity (Yun's square-free factorization)."""
    q = _trim(q)
    if len(q) <= 1:
        return False
    a, b = q, _deriv(q)
    c = _gcd(a, b)
    w, y = _divmod(a, c)[0], _divmod(b, c)[0]
    z = _sub(y, _deriv(w))
    i = 1
    while len(w) > 1:
        g = _gcd(w, z)
        if i % 2 == 1 and _real_roots(g) > 0:
            return True
        w = _divmod(w, g)[0]
        y = _divmod(z, g)[0]
        z = _sub(y, _deriv(w))
        i += 1
    return False


def _peval(p, t):
    v = 0.0
    for c in reversed(p):
        v = v * t + c
    return v


def check_poly(coeffs):
    """Is p(t) = sum coeffs[k] t^k of even degree and convex on all of R?  -> (ok, message)"""
    p = _trim([F(str(c).strip() or "0") for c in coeffs])
    d = len(p) - 1
    if d == 0:
        return True, "constant polynomial (convex)"
    if d % 2 == 1:
        return False, f"degree {d} is odd; an odd-degree polynomial is never convex" + \
            (" (use a linear term for degree 1)" if d == 1 else "")
    if p[-1] < 0:
        return False, f"the leading coefficient is negative, so p is concave far from 0"
    q = _deriv(_deriv(p))                      # p'' has even degree d-2 and positive leading coefficient
    if not _odd_multiplicity_real_root(q):
        return True, f"degree {d}, p''(t) ≥ 0 for every t (checked exactly)"
    # p'' changes sign somewhere: report a point where it is negative
    qf = [float(v) for v in q]
    bound = 1 + max(abs(v / qf[-1]) for v in qf[:-1])
    best = min((_peval(qf, -bound + 2 * bound * k / 20000), -bound + 2 * bound * k / 20000) for k in range(20001))
    where = f"; for example p''({best[1]:.4g}) = {best[0]:.4g}" if best[0] < 0 else ""
    return False, f"p''(t) is negative for some t, so p is not convex{where}"


# ---------------------------------------------------------------------------------------------
# Functions built from terms
# ---------------------------------------------------------------------------------------------

def _num(s):
    return float(F(str(s).strip() or "0"))


class Fn:
    def __init__(self, terms, n, name):
        self.terms = []
        for k, t in enumerate(terms):
            kind = t["type"]
            a = [_num(v) for v in (t.get("a") or [0] * n)]
            if len(a) != n:
                raise ValueError(f"{name}, term {k + 1}: expected {n} coefficients")
            b = _num(t.get("b", 0))
            if kind == "const":
                self.terms.append(("const", _num(t["c"]), None, None))
            elif kind == "lin":
                self.terms.append(("lin", None, a, b))
            elif kind == "exp":
                c = _num(t["c"])
                if c < 0:
                    raise ValueError(f"{name}, term {k + 1}: c·exp(…) needs c ≥ 0 (a negative c makes it concave)")
                self.terms.append(("exp", c, a, b))
            elif kind == "poly":
                ok, msg = check_poly(t["p"])
                if not ok:
                    raise ValueError(f"{name}, term {k + 1}: {msg}")
                p = [_num(v) for v in t["p"]]
                dp = [k2 * p[k2] for k2 in range(1, len(p))] or [0.0]
                self.terms.append(("poly", (p, dp), a, b))
            else:
                raise ValueError(f"{name}, term {k + 1}: unknown term type {kind}")

    def value(self, x):
        v = 0.0
        for kind, c, a, b in self.terms:
            if kind == "const":
                v += c
                continue
            t = sum(ai * xi for ai, xi in zip(a, x)) + b
            if kind == "lin":
                v += t
            elif kind == "exp":
                v += c * math.exp(t) if t < 700 else (math.inf if c > 0 else 0.0)
            else:
                v += _peval(c[0], t)
        return v

    def grad(self, x):
        g = [0.0] * len(x)
        for kind, c, a, b in self.terms:
            if kind == "const":
                continue
            t = sum(ai * xi for ai, xi in zip(a, x)) + b
            if kind == "lin":
                s = 1.0
            elif kind == "exp":
                s = c * math.exp(t) if t < 700 else (math.inf if c > 0 else 0.0)
            else:
                s = _peval(c[1], t)
            for i, ai in enumerate(a):
                if ai:
                    g[i] += s * ai
        return g


# ---------------------------------------------------------------------------------------------
# Gradient descent with backtracking
# ---------------------------------------------------------------------------------------------

def _norm(v):
    return math.sqrt(sum(u * u for u in v))


def _gd(phi, grad, x, tol, budget, path, stop=None, rule="bb"):
    """Gradient descent  x <- x - step * grad(x).  phi returns inf outside its domain, which the
    line search treats as 'step too long'. Returns (x, steps, reason).

    rule = "armijo": classic backtracking. Start from twice the last accepted step and halve until
           phi decreases by at least 1e-4 * step * ||grad||^2.
    rule = "bb":     Barzilai-Borwein step  step = s.s / s.y  (s = change in x, y = change in gradient),
           with the same halving safeguard against the largest of the last 10 values (non-monotone).
           Still a pure gradient step, but the step length adapts to the curvature, which helps a lot
           on the badly conditioned barrier problems."""
    step, hist = 1.0, []
    g = grad(x)
    val = phi(x)
    best, best_g, best_k = val, math.inf, 0
    for k in range(budget):
        gn = _norm(g)
        if not math.isfinite(gn):
            return x, k, "overflow"
        if gn <= tol:
            return x, k, "converged"
        if val < best - 1e-14 * max(1.0, abs(best)) or gn < 0.5 * best_g:
            best, best_g, best_k = min(best, val), min(best_g, gn), k
        elif k - best_k > 200:          # 200 steps with neither phi nor ||grad|| measurably better
            if rule == "bb":            # BB can crawl when curvatures differ wildly: finish with Armijo
                rule, hist, best_k = "armijo", [], k
            else:
                return x, k, "stalled"
        hist = (hist + [val])[-10:] if rule == "bb" else [val]
        ref = max(hist)
        step = step if rule == "bb" else step * 2.0
        while True:
            xn = [xi - step * gi for xi, gi in zip(x, g)]
            vn = phi(xn)
            if vn <= ref - 1e-4 * step * gn * gn:     # sufficient decrease
                break
            step *= 0.5
            if step * gn < 1e-15 * (1 + _norm(x)):   # no measurable progress left in floating point
                return x, k, "stalled"
        gnew = grad(xn)
        if rule == "bb":
            s = [a - b for a, b in zip(xn, x)]
            y = [a - b for a, b in zip(gnew, g)]
            sy = sum(a * b for a, b in zip(s, y))
            step = min(1e12, max(1e-12, sum(a * a for a in s) / sy)) if sy > 0 else min(1e12, step * 2)
        x, g, val = xn, gnew, vn
        path.append(x)
        if vn < -1e15 or _norm(x) > 1e12:
            return x, k + 1, "unbounded"
        if stop and stop(x):
            return x, k + 1, "stopped"
    return x, budget, "budget"


def _thin(path, cap=1500):
    if len(path) <= cap:
        return path
    stride = len(path) / cap
    out = [path[int(i * stride)] for i in range(cap)]
    out.append(path[-1])
    return out


def _constant(fn):
    return all(kind == "const" or not any(a) for kind, _, a, _ in fn.terms)


def _barrier(f, gs, n, x, tol, budget, mu, rule, path, delta=0.0):
    """Barrier method for  min f  s.t.  g_i(x) <= delta,  from a point with every g_i(x) < delta.
    Returns (x, steps, status, lam, gap, outer_rows, last_reason)."""
    m = len(gs)

    def phi(z):
        v = t * f.value(z)
        for g in gs:
            gv = g.value(z) - delta
            if not gv < 0:
                return math.inf
            v -= math.log(-gv)
        return v

    def grad(z):
        gr = [t * v for v in f.grad(z)]
        for g in gs:
            gv = g.value(z) - delta
            for i, gi in enumerate(g.grad(z)):
                gr[i] -= gi / gv
        return gr

    t, used, rows = 1.0, 0, []
    while True:
        x, k, why = _gd(phi, grad, x, tol * t, budget - used, path, rule=rule)
        used += k
        lam = [-1.0 / (t * (g.value(x) - delta)) for g in gs]
        rows.append({"t": t, "f": f.value(x), "gap": m / t, "steps": k, "why": why})
        if why == "unbounded":                     # f itself -> -inf, or x merely drifting away?
            return x, used, "unbounded" if f.value(x) < -1e9 else "diverging", lam, m / t, rows, why
        if why in ("budget", "overflow"):
            return x, used, "iteration_limit", lam, m / t, rows, why
        if m / t <= tol:
            return x, used, "optimal", lam, m / t, rows, why
        t *= mu


def solve(n, f_terms, g_terms_list, x0=None, tol=1e-6, max_iter=20000, mu=10.0, rule="bb", delta=1e-6):
    f = Fn(f_terms, n, "f")
    all_gs = [Fn(t, n, f"g{i + 1}") for i, t in enumerate(g_terms_list)]
    x = [_num(v) for v in (x0 or [0] * n)]
    if len(x) != n:
        raise ValueError("The starting point needs one value per variable")
    out = {"n": n, "m": len(all_gs), "x0": x, "tol": tol, "rule": rule, "outer": [], "path1": [], "path2": [],
           "dropped": []}

    # A constraint that does not depend on x is either always true (drop it) or never true.
    gs, idx = [], []
    for i, g in enumerate(all_gs):
        if _constant(g):
            if g.value([0.0] * n) > 0:
                out.update(status="infeasible", reason="constant", which=i + 1, x=x, f=f.value(x),
                           g=[h.value(x) for h in all_gs], iterations=0)
                return out
            out["dropped"].append(i + 1)
        else:
            gs.append(g)
            idx.append(i)
    m = len(gs)
    used = 0

    def finish(status, x, lam=None, **kw):
        full = None
        if lam is not None:                       # multipliers for every constraint, 0 for dropped ones
            full = [0.0] * len(all_gs)
            for j, i in enumerate(idx):
                full[i] = lam[j]
        out.update(status=status, x=x, f=f.value(x), g=[g.value(x) for g in all_gs], iterations=used, **kw)
        if full is not None:
            gf = f.grad(x)
            for lam_i, g in zip(full, all_gs):
                for i, gi in enumerate(g.grad(x)):
                    gf[i] += lam_i * gi
            out.update(lam=full, kkt=_norm(gf))
        return out

    # ---- no constraints: plain gradient descent ---------------------------------------------
    if m == 0:
        path = [x]
        x, used, why = _gd(f.value, f.grad, x, tol, max_iter, path, rule=rule)
        out["path2"] = _thin(path)
        status = {"converged": "optimal", "stalled": "optimal"}.get(why, "iteration_limit")
        if why == "unbounded":
            status = "unbounded" if f.value(x) < -1e9 else "diverging"
        return finish(status, x, grad_norm=_norm(f.grad(x)), stalled=why == "stalled")

    def gmax(z):
        return max(g.value(z) for g in gs)

    # ---- Phase I: find a strictly feasible point --------------------------------------------
    if not gmax(x) < 0:
        # Phase I is   min s  s.t.  g_i(x) <= s,  ||x - x0||^2 <= R^2.  The ball keeps the problem from
        # running off to infinity (e.g. g = exp(-x), which is never <= 0 but tends to 0).
        R2 = (1e4 * (1.0 + _norm(x))) ** 2
        out["phase1_radius"] = math.sqrt(R2)
        xc = x[:]

        def ball(xs):
            return R2 - sum((a - b) ** 2 for a, b in zip(xs, xc))

        def phi1(y):
            xs, s = y[:-1], y[-1]
            bv = ball(xs)
            if not bv > 0:
                return math.inf
            v = t * s - math.log(bv)
            for g in gs:
                d = s - g.value(xs)
                if not d > 0:
                    return math.inf
                v -= math.log(d)
            return v

        def grad1(y):
            xs, s = y[:-1], y[-1]
            bv = ball(xs)
            gr = [2 * (a - b) / bv for a, b in zip(xs, xc)] + [t]
            for g in gs:
                d = s - g.value(xs)
                for i, gi in enumerate(g.grad(xs)):
                    gr[i] += gi / d
                gr[-1] -= 1.0 / d
            return gr

        y, t, path, verdict = x + [gmax(x) + 1.0], 1.0, [x + [0.0]], None
        while True:
            y, k, why = _gd(phi1, grad1, y, tol * t, max_iter - used, path, stop=lambda z: gmax(z[:-1]) < 0, rule=rule)
            used += k
            if gmax(y[:-1]) < 0:
                verdict = "found"
            elif why in ("budget", "overflow"):
                verdict = "budget"
            elif why in ("converged", "stalled") and y[-1] - (m + 1) / t > max(1e3 * tol, 1e-6):
                verdict = "infeasible"          # min s >= s - (m+1)/t > 0, with a safety margin
            elif (m + 1) / t < tol:
                verdict = "no_interior"         # min s is 0 (to within tol): no strictly feasible point
            if verdict:
                break
            t *= mu
        out["path1"] = _thin([p[:n] for p in path])
        out["phase1"] = {"iterations": used, "s": y[-1], "bound": y[-1] - (m + 1) / t}
        x = y[:-1]
        if verdict == "infeasible":
            return finish("infeasible", x, reason="phase1", s_lower=y[-1] - (m + 1) / t)
        if verdict == "budget":
            return finish("iteration_limit", x)
        if verdict == "no_interior":
            # Slater's condition fails: there may be feasible points, but none strictly inside.
            # Solve the slightly relaxed problem g_i(x) <= delta instead, and say so.
            delta = max(delta, 2 * gmax(x))     # every g_i(x) < delta at the current point
            path = [x]
            x, k, status, lam, gap, rows, why = _barrier(f, gs, n, x, tol, max_iter - used, mu, rule, path, delta)
            used += k
            out["path2"], out["outer"] = _thin(path), rows
            return finish("relaxed" if status == "optimal" else status, x, lam=lam, gap=gap, delta=delta)

    # ---- Phase II: barrier method --------------------------------------------------------------
    path = [x]
    start = used
    x, k, status, lam, gap, rows, why = _barrier(f, gs, n, x, tol, max_iter - used, mu, rule, path)
    used += k
    out["path2"], out["outer"], out["phase2_iterations"] = _thin(path), rows, used - start
    return finish(status, x, lam=lam, gap=gap, stalled=why == "stalled")


def solve_json(payload):
    """Entry point for the web page: JSON in, JSON out."""
    try:
        p = json.loads(payload)
        return json.dumps(solve(int(p["n"]), p["f"], p.get("g", []), p.get("x0"),
                                float(p.get("tol", 1e-6)), int(p.get("max_iter", 20000)),
                                rule=p.get("rule", "bb")))
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


def check_json(payload):
    """Convexity check for one polynomial term: JSON list of coefficients in, JSON out."""
    try:
        ok, msg = check_poly(json.loads(payload))
        return json.dumps({"ok": ok, "message": msg})
    except Exception as e:
        return json.dumps({"ok": False, "message": f"not a number ({e})"})


if __name__ == "__main__":
    sq = lambda a, b: {"type": "poly", "a": a, "b": b, "p": ["0", "0", "1"]}
    # min (x1-3)^2 + (x2-2)^2  s.t.  x1^2 + x2^2 <= 4   -> x* = 2 (3,2)/sqrt(13)
    r = solve(2, [sq([1, 0], -3), sq([0, 1], -2)], [[sq([1, 0], 0), sq([0, 1], 0), {"type": "const", "c": "-4"}]])
    print(r["status"], [round(v, 5) for v in r["x"]], round(r["f"], 6), r["iterations"], "steps",
          "expected", [round(2 * 3 / 13 ** .5, 5), round(2 * 2 / 13 ** .5, 5)])
