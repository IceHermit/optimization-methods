"""Two-phase tableau simplex for  max c^T x  s.t.  Ax <= b, x >= 0.

Exact rational arithmetic (fractions) and Bland's rule, so results are exact
and the method cannot cycle. Works in CPython and in the browser via Pyodide.
"""
import json
from fractions import Fraction as F


def _fmt(q):
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def _snapshot(T, basis, cost, d, names, label):
    return {
        "label": label,
        "cols": names,
        "basis": [names[j] for j in basis],
        "rows": [[_fmt(v) for v in row] for row in T],
        "reduced": [_fmt(v) for v in d],
        "obj": _fmt(sum(cost[basis[i]] * T[i][-1] for i in range(len(T)))),
        "pivot": None,
    }


def _pivot(T, basis, r, c):
    p = T[r][c]
    T[r] = [v / p for v in T[r]]
    for i in range(len(T)):
        if i != r and T[i][c] != 0:
            f = T[i][c]
            T[i] = [a - f * b for a, b in zip(T[i], T[r])]
    basis[r] = c


def _iterate(T, basis, cost, usable, names, steps, phase):
    """Run simplex on tableau T. Only columns < usable may enter the basis."""
    m = len(T)
    it = 0
    while True:
        d = [cost[j] - sum(cost[basis[i]] * T[i][j] for i in range(m))
             for j in range(len(cost))]
        steps.append(_snapshot(T, basis, cost, d, names, f"Phase {phase}, iteration {it}"))
        enter = next((j for j in range(usable) if d[j] > 0), None)  # Bland
        if enter is None:
            return "optimal"
        rows = [i for i in range(m) if T[i][enter] > 0]
        if not rows:
            return "unbounded"
        leave = min(rows, key=lambda i: (T[i][-1] / T[i][enter], basis[i]))
        steps[-1]["pivot"] = [leave, enter]
        _pivot(T, basis, leave, enter)
        it += 1


def _solve_std(A, b, c, xnames=None):
    A = [[F(v) for v in row] for row in A]
    b = [F(v) for v in b]
    c = [F(v) for v in c]
    m, n = len(A), len(c)
    neg = [i for i in range(m) if b[i] < 0]
    na = len(neg)
    N = n + m + na
    names = (xnames or [f"x{j+1}" for j in range(n)]) + [f"s{i+1}" for i in range(m)] \
        + [f"a{k+1}" for k in range(na)]

    T, basis = [], []
    for i in range(m):
        row = A[i][:] + [F(0)] * (m + na) + [b[i]]
        row[n + i] = F(1)
        if b[i] < 0:                      # flip so rhs >= 0; slack becomes -1
            row = [-v for v in row]
            k = neg.index(i)
            row[n + m + k] = F(1)
            basis.append(n + m + k)
        else:
            basis.append(n + i)
        T.append(row)

    steps = []
    if na:                                # Phase I: max -(sum of artificials)
        cost1 = [F(0)] * (n + m) + [F(-1)] * na
        _iterate(T, basis, cost1, N, names, steps, 1)
        if sum(T[i][-1] for i in range(m) if basis[i] >= n + m) > 0:
            return {"status": "infeasible", "steps": steps}
        for i in range(m):                # pivot leftover zero-level artificials out
            if basis[i] >= n + m:
                j = next((j for j in range(n + m) if T[i][j] != 0), None)
                if j is not None:
                    _pivot(T, basis, i, j)

    cost2 = c + [F(0)] * (m + na)
    status = _iterate(T, basis, cost2, n + m, names, steps, 2)
    if status == "unbounded":
        return {"status": "unbounded", "steps": steps}

    x = [F(0)] * n
    for i, j in enumerate(basis):
        if j < n:
            x[j] = T[i][-1]
    # Dual of the standard form: y_i = -(reduced cost of slack s_i) at the optimum.
    d = [cost2[j] - sum(cost2[basis[i]] * T[i][j] for i in range(m))
         for j in range(len(cost2))]
    return {"status": "optimal", "x": x, "y": [-d[n + i] for i in range(m)], "steps": steps}


def solve(A, b, c, rel=None, sign=None):
    """max c^T x with rows  A_i x (rel_i) b_i  (rel: '<=', '>=', '=')
    and variable signs  (sign_j: '>=' for x>=0, '<=' for x<=0, 'free')."""
    A = [[F(v) for v in row] for row in A]
    b = [F(v) for v in b]
    c = [F(v) for v in c]
    m, n = len(A), len(c)
    rel = rel or ["<="] * m
    sign = sign or [">="] * n

    cols, xnames = [], []            # (original variable, factor): x_j = factor * column
    for j in range(n):
        if sign[j] == "<=":
            cols.append((j, -1)); xnames.append(f"x{j+1}⁻")
        else:
            cols.append((j, 1)); xnames.append(f"x{j+1}⁺" if sign[j] == "free" else f"x{j+1}")
            if sign[j] == "free":
                cols.append((j, -1)); xnames.append(f"x{j+1}⁻")
    rows = []                        # (original row, multiplier): every row becomes <=
    for i in range(m):
        if rel[i] in ("<=", "="):
            rows.append((i, 1))
        if rel[i] in (">=", "="):
            rows.append((i, -1))

    A2 = [[g * f * A[i][j] for (j, f) in cols] for (i, g) in rows]
    b2 = [g * b[i] for (i, g) in rows]
    c2 = [f * c[j] for (j, f) in cols]
    r = _solve_std(A2, b2, c2, xnames)
    if r["status"] != "optimal":
        return {"status": r["status"], "steps": r["steps"]}

    x, y = [F(0)] * n, [F(0)] * m
    for k, (j, f) in enumerate(cols):
        x[j] += f * r["x"][k]
    for k, (i, g) in enumerate(rows):
        y[i] += g * r["y"][k]        # '>=' row -> y <= 0, '=' row -> y free

    obj = sum(ci * xi for ci, xi in zip(c, x))
    slack = [b[i] - sum(A[i][j] * x[j] for j in range(n)) for i in range(m)]   # b - Ax
    w = [sum(A[i][j] * y[i] for i in range(m)) - c[j] for j in range(n)]       # A^T y - c
    dual_obj = sum(b[i] * y[i] for i in range(m))

    out = {"status": "optimal", "obj": _fmt(obj), "obj_float": float(obj),
           "dual_obj": _fmt(dual_obj), "steps": r["steps"]}
    for key, vec in (("x", x), ("y", y), ("slack", slack), ("w", w)):
        out[key] = [_fmt(q) for q in vec]
        out[key + "_float"] = [float(q) for q in vec]
    return out


def solve_json(payload):
    """Entry point for the web page: JSON in, JSON out."""
    try:
        p = json.loads(payload)
        return json.dumps(solve(p["A"], p["b"], p["c"], p.get("rel"), p.get("sign")))
    except Exception as e:  # bad input such as "abc"
        return json.dumps({"status": "error", "message": str(e)})


if __name__ == "__main__":
    r = solve([[1, 1], [1, 3], [1, 0]], [4, 6, 3], [3, 2])
    print(r["status"], r["x"], r["obj"])   # optimal ['3', '1'] 11
