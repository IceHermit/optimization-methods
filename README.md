# Simplex solver

Solves `max cᵀx  s.t.  Ax ≤ b, x ≥ 0` with the two-phase simplex method (exact fractions, Bland's rule).
The Python in `simplex.py` and `ellipsoid.py` runs in the browser through [Pyodide](https://pyodide.org), so the site is fully static.

## Run locally
- Command line: `python simplex.py`, `python ellipsoid.py`
- Web page: `python -m http.server`, then open http://localhost:8000 (opening `index.html` directly will not work, because the page fetches the Python files).

## Deploy on GitHub Pages
1. Create a repository and push all the files (`*.html`, `*.py`, `style.css`, `common.js`, this README) to the `main` branch.
2. In the repository go to Settings → Pages, choose "Deploy from a branch", select `main` and `/ (root)`, and save.
3. After a minute the site is live at `https://<your-username>.github.io/<repo-name>/`.

## Specialised solvers
Every page shares `simplex.py`, `style.css` and `common.js`, and a row of buttons at the top links between them.
- `index.html`: general LP with ≤, ≥, = constraints, free/negative variables, dual and complementary slackness, plus an ellipsoid-method feasibility check
- `game.html`: zero-sum matrix game, mixed Nash equilibrium (the column player's strategy is the dual solution)
- `classify.html`: max-margin linear classifier as an LP, with support vectors from the dual
- `diet.html`: minimum-cost diet with shadow prices

Nonlinear (convex):
- `convex.html` + `convex.py`: min f(x) s.t. gᵢ(x) ≤ 0 by gradient descent (log-barrier method for the constraints)

To add another tool, create a page that includes `common.js` and add it to the right group of `TOOL_GROUPS` there. LP pages call `loadSolver()`.

## Dark mode
`common.js` adds a light/dark toggle to the navigation on every page. Until the visitor picks a theme, the page follows the operating system's setting. The choice is stored in `localStorage` and applied while `<head>` loads, so pages never flash the wrong theme. All colours are CSS variables in `style.css` (`:root` for light, `:root[data-theme="dark"]` for dark), so new pages get both themes for free as long as they use the variables rather than fixed colours.

## Ellipsoid method (`ellipsoid.py`)
"Check feasibility (ellipsoid)" on the General LP page decides whether any x satisfies the constraints. It ignores the objective.

1. Equality constraints are removed exactly with rational Gaussian elimination: either they contradict each other, or every solution is x = x₀ + Nz. This matters because the ellipsoid method needs a feasible set with volume.
2. Every other constraint, including the variable signs, becomes a row g·z ≤ h. A centre is accepted when it violates no row by more than ε, confirmed in exact arithmetic.
3. Otherwise the most violated row gives a cut, and the next ellipsoid is the smallest one containing the remaining half. Options: **central** cuts through the centre (the textbook method) or **deep** cuts at the constraint itself (the default: fewer steps, more robust).

**Stopping rule.** R defaults to a Cramer/Hadamard bound: a feasible program always has a solution within distance R. If one exists, a ball of radius ρ = ε / max‖g‖ around it fits in every ellipsoid. So once the volume, which is tracked exactly through log det, drops below that ball's volume, the program is infeasible. A deep cut can also show that the whole ellipsoid is on the wrong side of a constraint, which proves the same thing at once. If R is set by hand, the verdict covers only points within R.

**Numerics.** The ellipsoid is stored as E = {c + Bu : ‖u‖ ≤ 1} (P = BBᵀ), which is much more stable than updating P directly. If the volume computed from B drifts from the exact one, the run stops with "no verdict" instead of risking a wrong answer. The page cross-checks every verdict against Phase I of the exact simplex method. For 2-variable programs it also draws each ellipsoid, its cut and the feasible region, with a slider and Play button.

Tested against simplex on about 3,900 random programs (1–10 variables, ≤ / ≥ / = rows, all sign types): deep cuts agreed every time, and central cuts never gave a wrong verdict (a few stopped as numerical breakdowns).

## Convex optimization (`convex.py`, `convex.html`)
Minimizes f(x) subject to gᵢ(x) ≤ 0 over x ∈ ℝⁿ (n ≤ 6). Each function is a sum of terms from four convex families. A convex function of an affine form is convex, and sums of convex functions are convex, so every f and gᵢ built this way is convex:

| term | form | condition |
|---|---|---|
| constant | c | any c |
| linear | a·x + b | any a, b |
| polynomial | p(a·x + b) | p of even degree with p″(t) ≥ 0 for every t |
| exponential | c·e^(a·x + b) | c ≥ 0 |

**Polynomial convexity is proved exactly.** With rational arithmetic, `check_poly` computes p″ and uses a square-free factorization (Yun) plus Sturm sequences to confirm that p″ has no real root of odd multiplicity and a positive leading coefficient, i.e. p″ ≥ 0 everywhere. Boundary cases such as p″ = 12(t − 1)² are accepted. Anything else is rejected with a point where p″ < 0.

**Method.**
- No constraints: gradient descent x ← x − α∇f(x).
- Constraints: log-barrier method. For t = 1, 10, 100, … gradient descent minimizes t·f(x) − Σ log(−gᵢ(x)), warm-started from the previous round. It stops when m/t ≤ tol (the duality-gap bound), and each round stops when ‖∇f + Σλᵢ∇gᵢ‖ ≤ tol with λᵢ = −1/(t·gᵢ(x)). The page reports x, f, gᵢ(x), the multipliers λᵢ and the KKT residual.
- Phase I (start not strictly feasible): the same method on min s s.t. gᵢ(x) ≤ s, inside a large ball around the start so the problem can't run off to infinity. It stops at the first strictly feasible point, or proves infeasibility (s cannot go below a positive bound).
- If the constraints have feasible points but no interior (Slater's condition fails, e.g. (x₁ − 1)² ≤ 0), the barrier method can't apply. The page says so and shows, with a warning, the solution of the relaxed problem gᵢ ≤ δ.
- Constraints that don't depend on x are decided directly.

**Step sizes.**
- *Barzilai–Borwein* (default): α = sᵀs / sᵀy from the last two iterates, with a non-monotone backtracking safeguard. It switches to backtracking if it stops making progress.
- *Backtracking*: classic Armijo halving.

Both are pure gradient steps. BB is usually far faster on the ill-conditioned barrier problems; the "Flat quartic valley" example takes 38 steps with BB and over 7,000 with backtracking.

**Plots.** For n = 2: contours of f, infeasible regions shaded, constraint boundaries, and the Phase I and gradient-descent paths. For n = 1: the graph of f with the path. For any n: |f(xₖ) − f(final)| over the steps.

**Testing.** Compared with SciPy's SLSQP on 900+ random problems built from all four term types (n ≤ 3, up to 3 constraints). No solution was worse than SciPy's, and no feasible problem was reported infeasible. Hard degenerate cases (feasible sets with no interior, optima at infinity) end with a clear "no verdict" or "relaxed" message rather than a wrong answer.
