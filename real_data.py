"""
CausalTwin on a REAL dataset: AI4I 2020 Predictive Maintenance (UCI).

What this adds on top of causaltwin.py
  * background knowledge (tiers): what can cause what (ambient/tool/torque -> temps/speed -> failure)
  * a NON-LINEAR failure model: failure depends on thresholds and interactions, so the
    failure node uses gradient boosting on its causal parents, not a linear equation
  * parents of failure chosen by held-out permutation importance (a non-linear dependence test)
  * validation against the failure rules documented by the dataset authors

Run:  python real_data.py            (needs numpy, scipy, pandas, scikit-learn)
"""
import itertools
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from causaltwin import discover, SCM

CSV = sys.argv[1] if len(sys.argv) > 1 else "data/ai4i2020.csv"
FEATS = ["air_temp", "quality", "tool_wear", "torque", "process_temp", "speed"]   # continuous layer
TIER = dict(air_temp=0, quality=0, tool_wear=0, torque=0, process_temp=1, speed=1)  # background knowledge
KNOBS = {"torque": (-0.5, 0.5), "speed": (-0.3, 0.3), "tool_wear": (-1.0, 0.0)}   # what an operator can change
LABEL = {"air_temp": "air temp", "quality": "product quality", "tool_wear": "tool wear",
         "torque": "torque", "process_temp": "process temp", "speed": "rotational speed"}
IDX = {v: i for i, v in enumerate(FEATS)}


def load(path):
    d = pd.read_csv(path)
    pick = lambda key: next(c for c in d.columns if key.lower() in c.lower())
    out = pd.DataFrame({
        "air_temp": d[pick("air temp")], "process_temp": d[pick("process temp")],
        "speed": d[pick("rotational")], "torque": d[pick("torque")], "tool_wear": d[pick("tool wear")],
        "quality": d[pick("type")].map({"L": 0, "M": 1, "H": 2}), "failure": d[pick("machine failure")]})
    for m in ("TWF", "HDF", "PWF", "OSF", "RNF"):
        out[m] = d[m] if m in d.columns else 0
    return out.dropna().reset_index(drop=True)


def documented_rules(s):
    """Failure rules documented by the dataset authors, applied to a state vector in FEATS order."""
    air, q, wear, tq, proc, sp = s
    power = tq * sp * 2 * np.pi / 60
    hit = []
    if proc - air < 8.6 and sp < 1380: hit.append("HDF(heat)")
    if power < 3500 or power > 9000: hit.append("PWF(power)")
    if wear * tq > (11000, 12000, 13000)[int(np.clip(round(q), 0, 2))]: hit.append("OSF(overstrain)")
    if wear >= 200: hit.append("TWF(tool-wear zone)")
    return hit


class RealTwin:
    def __init__(self, df, seed=0, n_boot=8):
        self.rng, self.n_boot = np.random.default_rng(seed), n_boot
        tr, te = train_test_split(df, test_size=0.25, random_state=seed, stratify=df["failure"])
        self.train, self.test = tr.reset_index(drop=True), te.reset_index(drop=True)
        X, y = self.train[FEATS].values.astype(float), self.train["failure"].values
        self.X, self.y = X, y

        # 1) discovery among continuous variables (PC) + background-knowledge orientation
        dirs, und = discover(X, {}, alpha=0.01)
        self.edges = self._orient(dirs, und)
        self.stability = self._edge_stability()
        self.scm = SCM(self.edges, X, {})

        # 2) parents of failure: variables whose shuffling hurts a held-out non-linear model
        Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
        full = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.08, random_state=seed).fit(Xa, ya)
        imp = permutation_importance(full, Xb, yb, scoring="neg_log_loss", n_repeats=8, random_state=seed)
        self.importance = dict(zip(FEATS, imp.importances_mean))
        self.fail_parents = [i for i in range(len(FEATS)) if imp.importances_mean[i] - 2 * imp.importances_std[i] > 0]

        # 3) failure model on those parents, plus bootstrap models for confidence intervals
        self.clf = self._fit_clf(X, y, seed)
        self.boots = []
        for b in range(n_boot):
            ix = self.rng.integers(0, len(X), len(X))
            self.boots.append(self._fit_clf(X[ix], y[ix], b + 1))
        self.auc = roc_auc_score(self.test["failure"], self.clf.predict_proba(self.test[FEATS].values[:, self.fail_parents])[:, 1])

    def _fit_clf(self, X, y, seed):
        return HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.08, random_state=seed).fit(X[:, self.fail_parents], y)

    def _orient(self, dirs, und):
        """Skeleton from PC; orientation: tiers first, then PC's own direction, then variable order."""
        edges = set()
        for a, b in list(dirs) + list(und):
            ta, tb = TIER[FEATS[a]], TIER[FEATS[b]]
            if ta != tb: edges.add((a, b) if ta < tb else (b, a))
            elif (a, b) in dirs or (b, a) in dirs: edges.add((a, b) if (a, b) in dirs else (b, a))
            else: edges.add((min(a, b), max(a, b)))
        return edges

    def _edge_stability(self, n=20):
        cnt, N = {}, len(self.X)
        for _ in range(n):
            d, u = discover(self.X[self.rng.integers(0, N, N)], {}, alpha=0.01)
            for e in self._orient(d, u): cnt[e] = cnt.get(e, 0) + 1
        return {e: cnt.get(e, 0) / n for e in self.edges}

    # ---- what-if ----
    def states(self, x, dos):
        return np.array([self.scm.counterfactual(x, {IDX[k]: v for k, v in do.items()}) for do in dos])

    def prob(self, S, clf=None):
        S = np.atleast_2d(S)
        return (clf or self.clf).predict_proba(S[:, self.fail_parents])[:, 1]

    def recommend(self, x, target=0.10, step=0.05):
        """Cheapest single or paired do() on operator knobs (cost = change in operating std-devs)."""
        sd = {k: self.X[:, IDX[k]].std() for k in KNOBS}
        grid = {k: [p for p in np.arange(lo, hi + 1e-9, step) if abs(p) > 1e-9] for k, (lo, hi) in KNOBS.items()}
        dos, meta = [], []
        for r in (1, 2):
            for combo in itertools.combinations(KNOBS, r):
                for pcts in itertools.product(*[grid[k] for k in combo]):
                    do = {k: x[IDX[k]] * (1 + p) for k, p in zip(combo, pcts)}
                    dos.append(do)
                    meta.append((sum(abs(do[k] - x[IDX[k]]) / sd[k] for k in combo), {k: p for k, p in zip(combo, pcts)}))
        S = self.states(x, dos)
        P = self.prob(S)
        ok = [i for i in np.argsort([m[0] for m in meta]) if P[i] <= target]
        out, seen = [], set()
        for i in ok:
            key = tuple(sorted(dos[i]))
            if key not in seen: seen.add(key); out.append((meta[i][0], dos[i], meta[i][1], S[i], P[i]))
        return out

    def explain(self, x):
        p0 = self.prob(x)[0]
        rows = []
        for v in FEATS:
            if v == "quality": continue
            sd = self.X[:, IDX[v]].std()
            drops = [p0 - self.prob(self.states(x, [{v: x[IDX[v]] + sgn * sd}]))[0] for sgn in (-1, 1)]
            rows.append((v, np.corrcoef(self.X[:, IDX[v]], self.y)[0, 1], max(drops)))
        return rows


def main():
    df = load(CSV)
    print("=" * 76 + f"\nCausalTwin on AI4I 2020 ({len(df)} rows, failure rate {df.failure.mean():.1%})\n" + "=" * 76)
    tw = RealTwin(df)

    print("\n[1] Discovered causal graph (continuous layer, tiers as background knowledge)")
    for a, b in sorted(tw.edges):
        print(f"  {LABEL[FEATS[a]]:>16} -> {LABEL[FEATS[b]]:<16} stability {tw.stability[(a, b)]:.0%}")
    print("  Parents of FAILURE (held-out permutation importance, non-linear):")
    for v in sorted(FEATS, key=lambda v: -tw.importance[v]):
        mark = "PARENT" if IDX[v] in tw.fail_parents else "-"
        print(f"    {LABEL[v]:>16}  importance {tw.importance[v]:+.4f}  {mark}")
    print(f"  Failure model hold-out ROC-AUC: {tw.auc:.3f}")

    # pick the highest-risk genuinely failing machine in the hold-out set
    T = tw.test
    T = T.assign(p=tw.prob(T[FEATS].values.astype(float)))
    pool = T[(T.failure == 1) & (T.RNF == 0) & (T.p < 0.95)].sort_values("p", ascending=False)   # skip saturated cases
    inc = pool.iloc[0]
    x = inc[FEATS].values.astype(float)
    print("\n[2] Live incident:", ", ".join(f"{LABEL[v]}={x[i]:.1f}" for i, v in enumerate(FEATS) if v != "quality"))
    print(f"    Predicted failure probability: {tw.prob(x)[0]:.0%}   (documented rules triggered: {documented_rules(x) or 'none'})")

    print("\n[3] Correlation vs causal effect (best risk drop from moving it 1 std-dev either way)")
    print(f"    {'variable':<18}{'corr w/ failure':>16}{'causal effect':>15}")
    for v, c, e in tw.explain(x):
        print(f"    {LABEL[v]:<18}{c:>16.2f}{e:>14.1%}")

    target = 0.10
    print(f"\n[4] Recommendation: cheapest intervention reaching P(failure) <= {target:.0%}")
    rec = tw.recommend(x, target)
    for cost, do, pct, S, p in rec[:3]:
        ps = np.array([tw.prob(S, m)[0] for m in tw.boots])
        desc = " + ".join(f"{LABEL[k]} {v * 100:+.0f}% (to {do[k]:.0f})" for k, v in pct.items())
        print(f"    cost {cost:4.1f} sd  {desc}\n               failure {tw.prob(x)[0]:.0%} -> {p:.0%}   [90% range {np.percentile(ps, 5):.0%}..{np.percentile(ps, 95):.0%}]"
              f"   documented rules after: {documented_rules(S) or 'none'}")
    if not rec: print("    no intervention within operating limits reaches the target")

    # validate on many held-out real failures against the documented rules
    cases = T[(T.failure == 1) & (T.RNF == 0)].sort_values("p", ascending=False).head(40)
    done = clear = 0
    for _, r in cases.iterrows():
        xr = r[FEATS].values.astype(float)
        rc = tw.recommend(xr, target)
        if rc:
            done += 1
            clear += not documented_rules(rc[0][3])
    print(f"\n[5] Validation on {len(cases)} held-out real failures")
    print(f"    twin found an in-limits fix for {done}/{len(cases)}; "
          f"{clear}/{done or 1} of those fixes also clear every documented failure rule")


if __name__ == "__main__":
    main()