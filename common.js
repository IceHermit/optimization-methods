// Shared by every page: theme (light/dark), tool navigation + a lazily loaded Python simplex solver.

// ---- Theme ---------------------------------------------------------------------------------
// Runs while <head> is parsed, so the page never flashes the wrong theme. A choice made with the
// toggle is remembered; until then the page follows the operating system's setting.
const THEME_KEY = "lp-theme";
const _dark = matchMedia("(prefers-color-scheme: dark)");
function storedTheme(){ try { return localStorage.getItem(THEME_KEY); } catch { return null; } }
function applyTheme(t){
  document.documentElement.dataset.theme = t;
  const b = document.getElementById("theme-toggle");
  if (b){
    const dark = t === "dark";
    b.setAttribute("aria-pressed", dark);
    b.title = dark ? "Switch to light mode" : "Switch to dark mode";
    b.innerHTML = (dark
      ? '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4.5"/><path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M4.9 4.9l1.8 1.8M17.3 17.3l1.8 1.8M4.9 19.1l1.8-1.8M17.3 6.7l1.8-1.8"/></svg>'
      : '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/></svg>')
      + `<span>${dark ? "Light" : "Dark"} mode</span>`;
  }
  document.dispatchEvent(new CustomEvent("themechange", {detail: t}));
}
applyTheme(storedTheme() || (_dark.matches ? "dark" : "light"));
_dark.addEventListener("change", e => { if (!storedTheme()) applyTheme(e.matches ? "dark" : "light"); });

// Navigation, grouped by kind of problem. Add a page by adding a row to the right group.
const TOOL_GROUPS = [
  ["Linear programming", [
    ["index.html", "General LP", "Simplex · ellipsoid feasibility"],
    ["game.html", "Zero-sum game", "Mixed Nash equilibrium"],
    ["classify.html", "Linear classifier", "Max-margin separator"],
    ["diet.html", "Diet problem", "Minimum-cost nutrition"],
  ]],
  ["Nonlinear (convex)", [
    ["convex.html", "Convex optimization", "Gradient descent · barrier"],
  ]],
];
document.addEventListener("DOMContentLoaded", () => {
  const nav = document.getElementById("tools"); if (!nav) return;
  const cur = location.pathname.split("/").pop() || "index.html";
  nav.innerHTML = TOOL_GROUPS.map(([label, tools]) =>
    `<div class="tool-group" role="group" aria-label="${label}"><div class="tool-group-label">${label}</div><div class="tool-row">` +
    tools.map(([h, t, d]) =>
      `<a href="${h}" class="tool${h === cur ? " on" : ""}"${h === cur ? ' aria-current="page"' : ""}><b>${t}</b><span>${d}</span></a>`).join("") +
    `</div></div>`).join("")
    + `<button type="button" class="theme" id="theme-toggle"></button>`;
  const btn = document.getElementById("theme-toggle");
  btn.onclick = () => {
    const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem(THEME_KEY, t); } catch {}
    applyTheme(t);
  };
  applyTheme(document.documentElement.dataset.theme);
});
let _solver;
function loadSolver() {            // resolves to (payload) => result object
  return _solver ??= (async () => {
    const py = await loadPyodide();
    py.runPython(await (await fetch("simplex.py")).text());
    const f = py.globals.get("solve_json");
    return p => JSON.parse(f(JSON.stringify(p)));
  })();
}
const pf = s => s.includes("/") ? s.split("/").reduce((a, b) => a / b) : parseFloat(s);
const negs = s => s[0] === "-" ? s.slice(1) : "-" + s;
const shown = (s, f) => s.includes("/") ? `${s} ≈ ${+f.toFixed(4)}` : s;
