"""
CausalTwin - a causal digital twin that discovers WHY a system fails.

Pipeline
  1. Ingest      : observational stream + logged interventions (setpoint changes)
  2. Discover    : PC skeleton (Fisher-z CI tests) -> orient with interventions,
                   v-structures and Meek rule 1
  3. Fit         : linear structural equations (SCM) per node
  4. What-if     : do(X=x) counterfactual on the CURRENT state (abduction-action-prediction)
  5. Recommend   : smallest intervention that brings failure probability under target
  6. Trust       : bootstrap edge stability + CI on predicted risk reduction,
                   plus a causal-vs-correlational explanation table
  7. Dynamic     : sliding-window re-discovery with graph diffs (drift detection)

Run:  python causaltwin.py        (needs numpy, scipy)
"""
import itertools
import numpy as np
from scipy import stats

# --------------------------------------------------------------------------
# 0. Simulated plant (ground truth is hidden from the engine; used only to score it)
# --------------------------------------------------------------------------
NOM = dict(ambient=25, load=60, coolant=12, lubricant=80, bearing_temp=70, wear=20, vibration=5, risk=-2.0)
VARS = list(NOM)
TRUE_EDGES = {("ambient", "coolant"), ("ambient", "bearing_temp"), ("load", "bearing_temp"),
              ("coolant", "bearing_temp"), ("bearing_temp", "wear"), ("lubricant", "wear"),
              ("wear", "vibration"), ("bearing_temp", "risk"), ("wear", "risk")}
CONTROLLABLE = ["coolant", "load", "lubricant"]      # things an operator can actually set


def simulate(n, rng, do=None, drift=False):
    """Linear-Gaussian plant. `do` = {var: value/array} forces a variable (a real intervention).
    drift=True adds a new mechanical path load -> vibration (a regime change)."""
    do = do or {}
    e = lambda s: rng.normal(0, s, n)
    d = {}
    def put(k, val):
        d[k] = np.broadcast_to(np.asarray(do[k], float), (n,)).copy() if k in do else val
    put("ambient", 25 + e(4))
    put("load", 60 + e(8))
    put("coolant", 12 + 0.5 * (d["ambient"] - 25) + e(1.0))
    put("lubricant", 80 + e(6))
    put("bearing_temp", 70 + 0.5 * (d["load"] - 60) + 0.8 * (d["ambient"] - 25) - 3.0 * (d["coolant"] - 12) + e(1.5))
    put("wear", 20 + 0.6 * (d["bearing_temp"] - 70) - 0.35 * (d["lubricant"] - 80) + e(2))
    # vibration is a SYMPTOM of wear: highly correlated with failure, but not a cause of it
    put("vibration", 5 + 0.15 * (d["wear"] - 20) + (0.08 * (d["load"] - 60) if drift else 0) + e(0.8))
    put("risk", -2.0 + 0.10 * (d["bearing_temp"] - 70) + 0.12 * (d["wear"] - 20) + e(0.3))  # failure log-odds
    return np.column_stack([d[v] for v in VARS])


def sigmoid(z): return 1 / (1 + np.exp(-z))


# --------------------------------------------------------------------------
# 1-3. Causal discovery + SCM fitting
# --------------------------------------------------------------------------
def fisher_z_indep(data, i, j, S, alpha):
    sub = np.corrcoef(data[:, [i, j] + list(S)], rowvar=False)
    P = np.linalg.pinv(sub)
    r = -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])
    r = np.clip(r, -0.9999, 0.9999)
    z = 0.5 * np.log((1 + r) / (1 - r)) * np.sqrt(len(data) - len(S) - 3)
    return 2 * (1 - stats.norm.cdf(abs(z))) > alpha            # True -> independent


def discover(obs, exps, alpha=0.01):
    """obs: (n,p) array. exps: {var_index: (m,p) array of randomised do(var) experiments}.
    Returns directed edge set (i,j) meaning i -> j and a list of unresolved undirected edges."""
    p = obs.shape[1]
    adj = {i: set(range(p)) - {i} for i in range(p)}
    sep = {}
    for size in range(0, 4):                                    # PC skeleton
        for i in range(p):
            for j in list(adj[i]):
                if j < i: continue
                for S in itertools.chain(itertools.combinations(sorted(adj[i] - {j}), size),
                                          itertools.combinations(sorted(adj[j] - {i}), size)):
                    if fisher_z_indep(obs, i, j, S, alpha):
                        adj[i].discard(j); adj[j].discard(i); sep[(i, j)] = sep[(j, i)] = set(S)
                        break
    und = {frozenset((i, j)) for i in adj for j in adj[i]}
    dirs = set()

    # (a) interventional orientation: a randomised do(a) either moves b or it doesn't
    for a, X in exps.items():
        for b in adj[a]:
            if frozenset((a, b)) not in und: continue
            moved = stats.pearsonr(X[:, a], X[:, b])[1] < alpha
            dirs.add((a, b) if moved else (b, a)); und.discard(frozenset((a, b)))
    # (b) v-structures from observational data
    for b in range(p):
        for a, c in itertools.combinations(sorted(adj[b]), 2):
            if c in adj[a] or b in sep.get((a, c), {b}): continue
            for u, v in ((a, b), (c, b)):
                if frozenset((u, v)) in und: dirs.add((u, v)); und.discard(frozenset((u, v)))
    # (c) Meek rule 1: a->b, b-c, a,c non-adjacent  =>  b->c
    changed = True
    while changed:
        changed = False
        for (a, b) in list(dirs):
            for c in adj[b]:
                if c != a and c not in adj[a] and frozenset((b, c)) in und:
                    dirs.add((b, c)); und.discard(frozenset((b, c))); changed = True
    return dirs, [tuple(sorted(e)) for e in und]


class SCM:
    """Linear structural causal model fitted on observational + experimental rows."""
    def __init__(self, edges, obs, exps):
        p = obs.shape[1]
        self.p, self.pa = p, {j: sorted(i for i, k in edges if k == j) for j in range(p)}
        self.order = self._topo()
        self.coef, self.b0, self.sd = {}, {}, {}
        for j in range(p):
            rows = [obs] + [X for a, X in exps.items() if a != j]   # skip rows where j was forced
            D = np.vstack(rows)
            A = np.column_stack([np.ones(len(D))] + [D[:, i] for i in self.pa[j]])
            beta = np.linalg.lstsq(A, D[:, j], rcond=None)[0]
            self.b0[j], self.coef[j] = beta[0], beta[1:]
            self.sd[j] = np.std(D[:, j] - A @ beta)

    def _topo(self):
        left, order = set(range(self.p)), []
        while left:
            ready = [j for j in left if all(i not in left for i in self.pa[j])] or [min(left)]
            order += sorted(ready); left -= set(ready)
        return order

    def counterfactual(self, x, do):
        """Abduction-action-prediction on one observed state x for do={idx: value}."""
        x, new = np.asarray(x, float), np.zeros(self.p)
        for j in self.order:
            mu = lambda v: self.b0[j] + sum(c * v[i] for c, i in zip(self.coef[j], self.pa[j]))
            u = x[j] - mu(x)                                     # exogenous residual of THIS unit
            new[j] = do[j] if j in do else mu(new) + u
        return new


# --------------------------------------------------------------------------
# 4-6. The twin: what-if, recommendation, confidence, explanation
# --------------------------------------------------------------------------
class CausalTwin:
    def __init__(self, exps, alpha=0.01, n_boot=40, seed=0):
        self.exps, self.alpha, self.n_boot = exps, alpha, n_boot
        self.rng = np.random.default_rng(seed)
        self.idx = {v: i for i, v in enumerate(VARS)}
        self.edges = None

    # ---- ingest / learn (call repeatedly on a sliding window) ----
    def update(self, window):
        old = self.edges
        self.edges, self.undirected = discover(window, self.exps, self.alpha)
        if self.undirected:                                      # fallback: risk is a sink
            r = self.idx["risk"]
            self.edges |= {(a, b) if b == r else (b, a) if a == r else (a, b) for a, b in self.undirected}
        r = self.idx["risk"]                                     # background knowledge: failure is an outcome, never a cause
        self.edges = {(b, a) if a == r else (a, b) for a, b in self.edges}
        self.model = SCM(self.edges, window, self.exps)
        self._window = window
        self.stability = self._bootstrap_edges()
        return None if old is None else (self.edges - old, old - self.edges)

    def _bootstrap_edges(self):
        n, cnt = len(self._window), {}
        for _ in range(self.n_boot):
            w = self._window[self.rng.integers(0, n, n)]
            ed, _ = discover(w, self.exps, self.alpha)
            for e in ed: cnt[e] = cnt.get(e, 0) + 1
        return {e: c / self.n_boot for e, c in cnt.items()}

    def name(self, e): return f"{VARS[e[0]]} -> {VARS[e[1]]}"

    def graph_report(self):
        rows = []
        for e in sorted(self.edges):
            rows.append(f"  {self.name(e):<26} stability {self.stability.get(e, 0):.0%}")
        return "\n".join(rows)

    # ---- what-if ----
    def prob(self, x, do=None, model=None):
        m = model or self.model
        do = {self.idx[k]: v for k, v in (do or {}).items()}
        return float(sigmoid(m.counterfactual(x, do)[self.idx["risk"]]))

    def what_if(self, x, do):
        base, after = self.prob(x), self.prob(x, do)
        return base, after

    # ---- recommendation: cheapest intervention (cost = size of change in operating std-devs) ----
    def recommend(self, x, target=0.30, max_frac=0.6):
        """Search single knobs, then pairs, for the cheapest do() reaching P(failure) <= target.
        Returns list of (cost_sd, {var: new_value}, {var: pct_change}) sorted by cost."""
        x = np.asarray(x, float)
        sd = {v: self._window[:, self.idx[v]].std() for v in CONTROLLABLE}
        # helpful direction per knob (sign of the causal effect around the current state)
        sign = {v: (1 if self.prob(x, {v: x[self.idx[v]] * 1.05}) < self.prob(x, {v: x[self.idx[v]] * 0.95}) else -1)
                for v in CONTROLLABLE}
        steps = np.arange(0, max_frac * 100 + 0.1, 2.5)
        res = []
        for k in (1, 2):
            for combo in itertools.combinations(CONTROLLABLE, k):
                for pcts in itertools.product(steps[1:], repeat=k):
                    do = {v: x[self.idx[v]] * (1 + sign[v] * p / 100) for v, p in zip(combo, pcts)}
                    if self.prob(x, do) <= target:
                        cost = sum(abs(do[v] - x[self.idx[v]]) / sd[v] for v in combo)
                        res.append((cost, do, {v: sign[v] * p for v, p in zip(combo, pcts)}))
        res.sort(key=lambda r: r[0])
        best_per_combo, seen = [], set()
        for r in res:                                            # keep cheapest per knob-combination
            key = tuple(sorted(r[1]))
            if key not in seen: seen.add(key); best_per_combo.append(r)
        return best_per_combo

    def risk_ci(self, x, do, n=40):
        """Bootstrap CI on the predicted risk drop (re-discovers + refits the graph each time)."""
        drops, N = [], len(self._window)
        for _ in range(n):
            w = self._window[self.rng.integers(0, N, N)]
            ed, _ = discover(w, self.exps, self.alpha)
            m = SCM(ed, w, self.exps)
            drops.append(self.prob(x, model=m) - self.prob(x, do, model=m))
        return np.percentile(drops, [5, 50, 95])

    # ---- explanation: correlation vs causal effect ----
    def explain(self, x):
        x = np.asarray(x, float)
        W = self._window
        rows = []
        for v in VARS[:-1]:
            j = self.idx[v]
            corr = np.corrcoef(W[:, j], W[:, self.idx["risk"]])[0, 1]
            sd = W[:, j].std()
            eff = self.prob(x) - self.prob(x, {v: x[j] - sd})     # risk drop if v lowered by 1 sd
            rows.append((v, corr, eff))
        return rows


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(7)
    print("=" * 74 + "\nCausalTwin demo: bearing-failure risk in a simulated plant\n" + "=" * 74)

    # historical data: 3000 normal operating rows + logged randomised setpoint experiments
    obs = simulate(3000, rng)
    exps = {}
    for v in CONTROLLABLE:
        k = VARS.index(v)
        exps[k] = simulate(400, rng, do={v: NOM[v] + rng.normal(0, 4 if v != "lubricant" else 8, 400) * (2 if v == "load" else 1)})

    twin = CausalTwin(exps)
    twin.update(obs)

    found = {(VARS[a], VARS[b]) for a, b in twin.edges}
    tp, fp, fn = len(found & TRUE_EDGES), len(found - TRUE_EDGES), len(TRUE_EDGES - found)
    print(f"\n[1] Discovered causal graph  (vs hidden ground truth: {tp} correct, {fp} spurious, {fn} missed)")
    print(twin.graph_report())

    # live incident: hot day, heavy load, low lubricant, cooling not keeping up
    x = simulate(1, np.random.default_rng(3), do=dict(ambient=36, load=76, lubricant=64, coolant=10))[0]
    print("\n[2] Live state:", ", ".join(f"{v}={x[i]:.1f}" for i, v in enumerate(VARS[:-1])))
    print(f"    Predicted failure probability: {twin.prob(x):.0%}")

    print("\n[3] Correlation vs causation (risk drop if the variable is lowered by 1 std-dev)")
    print(f"    {'variable':<14}{'corr w/ risk':>13}{'causal effect':>16}")
    for v, c, e in twin.explain(x):
        print(f"    {v:<14}{c:>13.2f}{e:>15.1%}")
    print("    -> vibration looks like the best predictor, but intervening on it does nothing.")

    print("\n[4] What-if simulator")
    for do in [{"vibration": NOM["vibration"]}, {"coolant": x[VARS.index('coolant')] * 1.2}, {"lubricant": 80}]:
        b, a = twin.what_if(x, do)
        print(f"    do({list(do)[0]} = {list(do.values())[0]:.1f}):  {b:.0%} -> {a:.0%}")

    target = 0.30
    print(f"\n[5] Recommendation: cheapest intervention reaching P(failure) <= {target:.0%} (cost in operating std-devs)")
    rec = twin.recommend(x, target)
    for cost, do, pct in rec[:4]:
        lo, med, hi = twin.risk_ci(x, do, n=25)
        desc = " + ".join(f"{v} {p:+.1f}% (to {do[v]:.1f})" for v, p in pct.items())
        print(f"    cost {cost:4.1f} sd  {desc}\n               predicted risk drop {med:.0%}  [90% CI {lo:.0%}..{hi:.0%}]")
    if rec:
        cost, do, pct = rec[0]
        print(f"\n    ==> RECOMMENDED: {', '.join(f'{v} {p:+.1f}%' for v, p in pct.items())}  "
              f"(failure probability {twin.prob(x):.0%} -> {twin.prob(x, do):.0%})")
        # verify against the hidden plant: replay the same incident with the action applied
        base = dict(ambient=36, load=76, lubricant=64, coolant=10)
        truth = lambda d: float(sigmoid(simulate(400, np.random.default_rng(3), do={**base, **d})[:, -1].mean()))
        print(f"    Ground-truth plant (mean over noise): {truth({}):.0%} -> {truth(do):.0%}")

    # ---- dynamic twin: regime change halfway through the stream ----
    print("\n[6] Dynamic graph: sliding 2000-row window; a new mechanical path load -> vibration starts at t=2000")
    stream = np.vstack([simulate(2000, rng), simulate(2000, rng, drift=True), simulate(1000, rng, drift=True)])
    dyn = CausalTwin(exps, n_boot=10)
    for t in (2000, 3000, 4000, 5000):
        diff = dyn.update(stream[t - 2000:t])
        tag = "baseline" if diff is None else (f"added {[dyn.name(e) for e in diff[0]]}  removed {[dyn.name(e) for e in diff[1]]}"
                                              if diff[0] or diff[1] else "no change")
        print(f"    window ending t={t}: {len(dyn.edges)} edges, {tag}")


if __name__ == "__main__":
    main()