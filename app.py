"""
CausalTwin dashboard.   Run:  streamlit run app.py
Needs data/ai4i2020.csv, causaltwin.py and real_data.py in the same project.
"""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from real_data import load, RealTwin, documented_rules, FEATS, IDX, KNOBS, LABEL

st.set_page_config(page_title="CausalTwin", layout="wide")


@st.cache_resource(show_spinner="Learning the causal model from the data (about 10 seconds)...")
def build():
    tw = RealTwin(load("data/ai4i2020.csv"))
    T = tw.test.copy()
    T["p"] = tw.prob(T[FEATS].values.astype(float))
    return tw, T


def draw_graph(tw):
    pos = {"air_temp": (0, 3), "quality": (0, 2), "tool_wear": (0, 1), "torque": (0, 0),
           "process_temp": (1, 2.5), "speed": (1, 0.5), "failure": (2, 1.5)}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    edges = [(FEATS[a], FEATS[b]) for a, b in tw.edges] + [(FEATS[i], "failure") for i in tw.fail_parents]
    for a, b in edges:
        ax.annotate("", xy=pos[b], xytext=pos[a],
                    arrowprops=dict(arrowstyle="->", color="#777", lw=1.3, shrinkA=24, shrinkB=24))
    for n, (x, y) in pos.items():
        color = "#d9534f" if n == "failure" else "#5cb85c" if n in KNOBS else "#cfcfcf"
        ax.scatter(x, y, s=2800, color=color, zorder=3)
        ax.text(x, y, LABEL.get(n, "FAILURE").replace(" ", "\n"), ha="center", va="center", fontsize=8, zorder=4)
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.6, 3.6); ax.axis("off")
    return fig


tw, T = build()
pool = T[(T.failure == 1) & (T.RNF == 0)].sort_values("p", ascending=False).head(25)

st.title("CausalTwin: why is this machine failing, and what is the smallest fix?")
st.caption("Causal digital twin on the AI4I 2020 predictive-maintenance data. "
           "Predictions come from interventions on a learned causal model, not from correlations.")

with st.sidebar:
    st.header("1. Pick a failing machine")
    choice = st.selectbox("Held-out real failure", list(pool.index),
                          format_func=lambda i: f"machine #{i}  (predicted risk {pool.loc[i, 'p']:.0%})")
    target = st.slider("Target failure probability", 0.01, 0.30, 0.10, 0.01)
    st.header("2. What-if: change a knob")
    sl = {k: st.slider(f"{LABEL[k]} change (%)", int(lo * 100), int(hi * 100), 0, 1) for k, (lo, hi) in KNOBS.items()}

x = pool.loc[choice, FEATS].values.astype(float)
p0 = tw.prob(x)[0]
do = {k: x[IDX[k]] * (1 + v / 100) for k, v in sl.items() if v != 0}
S = tw.states(x, [do])[0] if do else x
p1 = tw.prob(S)[0]
rng = [tw.prob(S, m)[0] for m in tw.boots]

left, right = st.columns([1, 1])
with left:
    st.subheader("Current state vs what-if")
    a, b = st.columns(2)
    a.metric("Failure probability now", f"{p0:.0%}")
    b.metric("After what-if", f"{p1:.0%}", delta=f"{(p1 - p0) * 100:+.0f} pts", delta_color="inverse")
    st.caption(f"90% model range after what-if: {np.percentile(rng, 5):.0%} to {np.percentile(rng, 95):.0%}")
    names = [LABEL[v] for v in FEATS if v != "quality"]
    keep = [i for i, v in enumerate(FEATS) if v != "quality"]
    st.dataframe(pd.DataFrame({"now": x[keep], "after what-if": S[keep]}, index=names).round(1))
    st.write("Documented failure rules triggered now:", ", ".join(documented_rules(x)) or "none")
    st.write("Documented failure rules triggered after what-if:", ", ".join(documented_rules(S)) or "none")
with right:
    st.subheader("Learned causal graph")
    fig = draw_graph(tw)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Green = knobs an operator can change. Red = failure. Arrows = learned or tier-constrained causal links.")

st.subheader("Recommended intervention")
rec = tw.recommend(x, target)
if rec:
    rows = []
    for cost, d, pct, Sx, p in rec[:3]:
        r = [tw.prob(Sx, m)[0] for m in tw.boots]
        rows.append({"change": " + ".join(f"{LABEL[k]} {v * 100:+.0f}% (to {d[k]:.0f})" for k, v in pct.items()),
                     "failure after": f"{p:.0%}", "90% range": f"{np.percentile(r, 5):.0%} to {np.percentile(r, 95):.0%}",
                     "documented rules after": ", ".join(documented_rules(Sx)) or "none", "cost (sd)": round(cost, 2)})
    st.dataframe(pd.DataFrame(rows))
    st.success(f"Smallest fix: {rows[0]['change']}  ->  failure {p0:.0%} to {rows[0]['failure after']}")
else:
    st.warning("No intervention within operating limits reaches this target. Try a higher target.")

st.subheader("Correlation vs causal effect")
ex = tw.explain(x)
st.bar_chart(pd.DataFrame({"correlation with failure": [c for _, c, _ in ex],
                           "causal effect (risk drop from a 1 sd move)": [e for _, _, e in ex]},
                          index=[LABEL[v] for v, _, _ in ex]))
st.caption("A variable can correlate with failure yet do nothing when changed, and the reverse.")

with st.expander("Validation against the failure rules documented by the dataset authors"):
    if st.button("Run validation on the 25 highest-risk held-out failures"):
        done = clear = 0
        for _, r in pool.iterrows():
            rc = tw.recommend(r[FEATS].values.astype(float), target)
            if rc:
                done += 1
                clear += not documented_rules(rc[0][3])
        st.write(f"Fix found for {done}/{len(pool)} machines; {clear}/{done or 1} of those clear every documented rule.")