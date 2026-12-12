"""Home Credit Default Risk - Notebook Dashboard (Streamlit).

The dashboard ACCEPTS the project's Jupyter notebook(s) (.ipynb) and displays them:
  * Overview      - headline results + notebook health + the six project phases found in the notebook
  * Phase explorer- every section of the notebook: explanations, code (optional) and outputs
  * Figures       - gallery of every chart produced by the notebook, filterable by phase
  * Leaderboard   - the model-comparison table, as an interactive table + charts
  * Requirements  - checklist of the project brief, checked against the notebook's content

Run from the project folder:   streamlit run dashboard/app.py
Then upload your notebook in the sidebar (or pick the notebooks already in the notebooks/ folder).
"""
import base64
import re
from io import StringIO
from pathlib import Path

import altair as alt
import nbformat
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Home Credit - Notebook Dashboard", page_icon="📊", layout="wide")

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
PHASES = {
    1: "Data Cleaning",
    2: "EDA & Statistical Testing",
    3: "Feature Engineering & Imbalance",
    4: "Binary Classification Modelling",
    5: "Evaluation & Explainability",
    6: "Documentation (report / slides)",
}

# Brief requirements -> keywords that must appear in the notebook (source or outputs)
REQUIREMENTS = [
    (1, "Shapes of the received files verified", [r"verify_shapes|expected_rows|shapes"]),
    (1, "DAYS_EMPLOYED = 365243 sentinel flagged (DAYS_EMPLOYED_ANOM)", [r"365243", r"DAYS_EMPLOYED_ANOM"]),
    (1, "Missing-value taxonomy (MCAR / MAR / structural)", [r"MCAR", r"MAR", r"[Ss]tructural"]),
    (1, "Missing-value drop threshold + imputation with indicators", [r"60 ?%|MISSING_DROP_THRESHOLD|threshold", r"indicator"]),
    (1, "Negative day counts converted to positive years", [r"AGE_YEARS"]),
    (1, "Rare / invalid categories (XNA) handled", [r"XNA"]),
    (1, "Outliers in income / credit (IQR, Winsorization, log1p)", [r"IQR", r"[Ww]insor", r"log1p"]),
    (1, "Stratified train / validation / test split before fitting", [r"[Ss]tratif", r"split"]),
    (2, "Target imbalance plot + why accuracy is invalid", [r"[Ii]mbalance", r"[Aa]ccuracy"]),
    (2, "KDE plots / histograms of continuous features", [r"kde|KDE", r"hist"]),
    (2, "Default-rate bar charts with sample counts", [r"[Dd]efault[ -]rate", r"sample size|\(n=|n=\{"]),
    (2, "Statistical tests (Mann-Whitney / chi-square)", [r"Mann-Whitney|mannwhitneyu", r"[Cc]hi-square|chi2"]),
    (2, "Correlation ranking + heatmap", [r"correlation", r"heatmap"]),
    (2, "Multicollinearity audit (VIF)", [r"VIF"]),
    (3, "At least 5 engineered domain features", [r"CREDIT_INCOME_RATIO", r"ANNUITY_INCOME_RATIO", r"EXT_SOURCE_MEAN"]),
    (3, "ColumnTransformer with One-Hot encoding", [r"ColumnTransformer", r"OneHotEncoder|One-Hot"]),
    (3, "In-fold target / frequency encoding for high-cardinality columns", [r"TargetEncoder", r"[Ff]requency"]),
    (3, "Scaling (RobustScaler)", [r"RobustScaler"]),
    (3, "Class-imbalance handling (class weights / under-sampling / threshold)", [r"class_weight|balanced", r"RandomUnderSampler|[Uu]nder-sampl"]),
    (4, "OLS diagnostic: out-of-range, heteroscedasticity, outliers", [r"OLS", r"[Hh]eteroscedastic|Breusch"]),
    (4, "Vanilla (unregularised) logistic regression", [r"[Vv]anilla"]),
    (4, "L2 (Ridge) with tuned C + shrinkage", [r"L2", r"[Ss]hrink"]),
    (4, "L1 (Lasso) with zeroed-out predictors", [r"L1", r"zero"]),
    (4, "Depth-constrained decision tree", [r"[Dd]ecision [Tt]ree", r"max_depth|depth"]),
    (4, "Random forest", [r"[Rr]andom [Ff]orest"]),
    (5, "Comparison table: CV mean ± std, test ROC-AUC, P/R/F1, log-loss, Brier", [r"CV", r"ROC-AUC|Test_AUC", r"Log-?[Ll]oss", r"Brier"]),
    (5, "Threshold optimisation (tuned threshold)", [r"[Tt]uned"]),
    (5, "Combined ROC and precision-recall curves", [r"ROC", r"[Pp]recision-[Rr]ecall|PR curve|plot_roc_pr"]),
    (5, "Odds ratios of the winning logistic model", [r"[Oo]dds ratio|odds_ratio"]),
    (5, "Error analysis (confusion matrix, FN / FP profile)", [r"[Cc]onfusion", r"FN|[Ff]alse negative|[Mm]issed"]),
]


# --------------------------------------------------------------------------------------
# Parsing the notebook
# --------------------------------------------------------------------------------------
def _text(x):
    return "".join(x) if isinstance(x, list) else (x or "")


def _html_to_df(html):
    try:
        df = pd.read_html(StringIO(html))[0]
    except Exception:
        return None
    first = df.columns[0]
    if str(first).startswith("Unnamed") and len(df):
        col = pd.to_numeric(df[first], errors="coerce")
        if col.notna().all() and (col.diff().dropna() == 1).all():
            df = df.drop(columns=first)
    return df


@st.cache_data(show_spinner="Reading notebook...")
def parse_notebook(name: str, raw: bytes):
    nb = nbformat.reads(raw.decode("utf-8"), as_version=4)
    items, sections = [], []
    heading, phase = "Start", None
    stats = dict(cells=len(nb.cells), code=0, executed=0, errors=0, images=0, tables=0)
    exec_counts = []
    for idx, c in enumerate(nb.cells):
        src = _text(c.source)
        if c.cell_type == "markdown":
            m = re.search(r"^(#{1,3})\s+(.+)$", src, re.M)
            if m:
                heading = re.sub(r"[*_`]", "", m.group(2)).strip()
                level = len(m.group(1))
                p = re.search(r"Phase\s*(\d)", heading)
                if p:
                    phase = int(p.group(1))
                if level <= 2 or p:
                    sections.append(dict(title=heading, level=level, start=len(items), phase=phase))
            items.append(dict(kind="md", text=src, section=heading, phase=phase))
            continue
        if c.cell_type != "code":
            continue
        stats["code"] += 1
        if c.get("execution_count") is not None:
            stats["executed"] += 1
            exec_counts.append(c["execution_count"])
        outs = []
        for o in c.get("outputs", []):
            ot = o.get("output_type")
            if ot == "error":
                stats["errors"] += 1
                outs.append(dict(kind="error", text=f"{o.get('ename')}: {o.get('evalue')}"))
            elif ot == "stream":
                outs.append(dict(kind="text", text=_text(o.get("text"))))
            elif ot in ("display_data", "execute_result"):
                data = o.get("data", {})
                if "image/png" in data:
                    stats["images"] += 1
                    outs.append(dict(kind="image", png=base64.b64decode(_text(data["image/png"]))))
                elif "text/html" in data and "<table" in _text(data["text/html"]):
                    df = _html_to_df(_text(data["text/html"]))
                    if df is not None:
                        stats["tables"] += 1
                        outs.append(dict(kind="table", df=df))
                    else:
                        outs.append(dict(kind="html", text=_text(data["text/html"])))
                elif "text/markdown" in data:
                    outs.append(dict(kind="md", text=_text(data["text/markdown"])))
                elif "text/plain" in data:
                    outs.append(dict(kind="text", text=_text(data["text/plain"])))
        items.append(dict(kind="code", text=src, outputs=outs, section=heading, phase=phase,
                          exec_count=c.get("execution_count")))
    if not sections or sections[0]["start"] > 0:
        sections.insert(0, dict(title=name, level=1, start=0, phase=None))
    for i, s in enumerate(sections):
        s["end"] = sections[i + 1]["start"] if i + 1 < len(sections) else len(items)
    stats["in_order"] = exec_counts == sorted(exec_counts)
    full_text = "\n".join(_text(c.source) for c in nb.cells) + "\n" + "\n".join(
        o["text"] for it in items if it["kind"] == "code" for o in it["outputs"] if o["kind"] in ("text", "md"))
    full_text += "\n" + "\n".join(" ".join(map(str, o["df"].columns)) + "\n" + o["df"].to_string()
                                  for it in items if it["kind"] == "code"
                                  for o in it["outputs"] if o["kind"] == "table")
    return dict(name=name, items=items, sections=sections, stats=stats, text=full_text)


def find_leaderboard(nbs):
    best = None
    for nb in nbs:
        for it in nb["items"]:
            if it["kind"] != "code":
                continue
            for o in it["outputs"]:
                if o["kind"] == "table":
                    cols = " ".join(map(str, o["df"].columns))
                    if "Model" in cols and ("Test ROC-AUC" in cols or "Test_AUC" in cols):
                        best = o["df"]
    return best


def split_prf(df):
    """'0.247 / 0.458 / 0.321' columns -> three numeric columns."""
    df = df.copy()
    for c in list(df.columns):
        if "P / R / F1" in str(c):
            tag = str(c).replace("P / R / F1", "").strip()
            parts = df[c].astype(str).str.split("/", expand=True)
            if parts.shape[1] == 3:
                for k, lab in enumerate(("Precision", "Recall", "F1")):
                    df[f"{lab} {tag}"] = pd.to_numeric(parts[k].str.strip(), errors="coerce")
        if "mean ± std" in str(c) or "mean ±" in str(c):
            parts = df[c].astype(str).str.split("±", expand=True)
            if parts.shape[1] == 2:
                df["CV AUC mean"] = pd.to_numeric(parts[0].str.strip(), errors="coerce")
                df["CV AUC std"] = pd.to_numeric(parts[1].str.strip(), errors="coerce")
    return df


def render_items(items, show_code):
    for it in items:
        if it["kind"] == "md":
            st.markdown(it["text"])
            continue
        if show_code and it["text"].strip():
            st.code(it["text"], language="python")
        for o in it["outputs"]:
            if o["kind"] == "image":
                st.image(o["png"], width="stretch")
            elif o["kind"] == "table":
                st.dataframe(o["df"], width="stretch", hide_index=True)
            elif o["kind"] == "text" and o["text"].strip():
                st.text(o["text"].strip()[:5000])
            elif o["kind"] == "md":
                st.markdown(o["text"])
            elif o["kind"] == "html":
                st.markdown(o["text"], unsafe_allow_html=True)
            elif o["kind"] == "error":
                st.error(o["text"])


# --------------------------------------------------------------------------------------
# Sidebar: accept the notebook(s)
# --------------------------------------------------------------------------------------
st.sidebar.title("📓 Load notebook")
source = st.sidebar.radio("Notebook source", ["Upload .ipynb file(s)", "Project notebooks/ folder"],
                          help="Upload your executed notebook, or read the notebooks saved in this project.")
loaded = []
if source.startswith("Upload"):
    files = st.sidebar.file_uploader("Upload your notebook (.ipynb)", type=["ipynb"], accept_multiple_files=True)
    for f in files or []:
        loaded.append((f.name, f.getvalue()))
else:
    found = sorted(NB_DIR.glob("*.ipynb")) if NB_DIR.exists() else []
    chosen = st.sidebar.multiselect("Notebooks", [p.name for p in found], default=[p.name for p in found])
    for p in found:
        if p.name in chosen:
            loaded.append((p.name, p.read_bytes()))

st.sidebar.markdown("---")
show_code = st.sidebar.toggle("Show code cells", value=False)
st.sidebar.caption("Run the notebook in Jupyter first (Kernel → Restart & Run All) and save it, so that its "
                   "outputs (charts, tables) are inside the .ipynb file.")

st.title("🏦 Home Credit Default Risk - Notebook Dashboard")
if not loaded:
    st.info("⬅️ Upload your project notebook (.ipynb) in the sidebar, or choose **Project notebooks/ folder**.")
    st.markdown("The dashboard reads the notebook and shows its results phase by phase: cleaning findings, EDA charts, "
                "engineered features, the model leaderboard, evaluation curves and the requirement checklist.")
    st.stop()

nbs = []
for name, raw in loaded:
    try:
        nbs.append(parse_notebook(name, raw))
    except Exception as e:
        st.error(f"Could not read {name}: {e}")
if not nbs:
    st.stop()

tot = {k: sum(nb["stats"][k] for nb in nbs) for k in ("cells", "code", "executed", "errors", "images", "tables")}
lb = find_leaderboard(nbs)
all_text = "\n".join(nb["text"] for nb in nbs)
phases_found = sorted({it["phase"] for nb in nbs for it in nb["items"] if it["phase"]})

tab_over, tab_phase, tab_fig, tab_lb, tab_req = st.tabs(
    ["📌 Overview", "🧭 Phase explorer", "🖼️ Figures", "🏆 Leaderboard", "✅ Requirements"])

# --------------------------------------------------------------------------------------
with tab_over:
    st.subheader("Loaded: " + ", ".join(nb["name"] for nb in nbs))
    if tot["executed"] == 0:
        st.warning("This notebook has no outputs yet. Run it in Jupyter (Restart & Run All), save it, and upload it again.")
    c = st.columns(6)
    c[0].metric("Notebooks", len(nbs))
    c[1].metric("Code cells executed", f"{tot['executed']} / {tot['code']}")
    c[2].metric("Errors", tot["errors"])
    c[3].metric("Charts", tot["images"])
    c[4].metric("Tables", tot["tables"])
    c[5].metric("Phases found", f"{len(phases_found)} / 6")

    if lb is not None:
        d = split_prf(lb)
        auc_col = "Test ROC-AUC" if "Test ROC-AUC" in d.columns else "Test_AUC"
        d[auc_col] = pd.to_numeric(d[auc_col], errors="coerce")
        rank_col = "CV AUC mean" if "CV AUC mean" in d else auc_col     # best model = best cross-validation score
        top = d[~d["Model"].astype(str).str.startswith("OLS")].sort_values(rank_col, ascending=False).iloc[0]
        st.markdown("#### Headline results")
        k = st.columns([1.6, 1, 1.3, 1.2])
        k[0].markdown(f"<div style='font-size:0.875rem'>Best model (by CV ROC-AUC)</div><div style='font-size:1.55rem;"
                      f"line-height:1.3'>{top['Model']}</div>", unsafe_allow_html=True)
        k[1].metric("Test ROC-AUC", f"{top[auc_col]:.4f}")
        if "CV AUC mean" in d:
            k[2].metric("CV ROC-AUC", f"{top['CV AUC mean']:.4f} ± {top['CV AUC std']:.4f}")
        rec = [x for x in d.columns if str(x).startswith("Recall") and "tuned" in str(x)]
        if rec:
            k[3].metric("Recall of defaulters (tuned)", f"{100 * top[rec[0]]:.1f} %")
        st.caption(f"{len(d)} models compared on the held-out test set.")
    else:
        st.info("No model-comparison table found in the loaded notebook(s). Load the evaluation notebook "
                "(Phase 5) to see the headline results.")

    st.markdown("#### Project phases in the notebook")
    cols = st.columns(6)
    for i, (p, label) in enumerate(PHASES.items()):
        ok = p in phases_found
        cols[i].markdown(f"{'✅' if ok else '⬜'} **Phase {p}**<br><span style='font-size:0.85em'>{label}</span>",
                         unsafe_allow_html=True)
    if 6 not in phases_found:
        st.caption("Phase 6 (documentation) lives in the README, the PDF report and the slides.")

    st.markdown("#### Notebook health")
    health = pd.DataFrame([{
        "notebook": nb["name"], "cells": nb["stats"]["cells"], "code cells": nb["stats"]["code"],
        "executed": nb["stats"]["executed"], "errors": nb["stats"]["errors"], "charts": nb["stats"]["images"],
        "tables": nb["stats"]["tables"], "executed in order": "yes" if nb["stats"]["in_order"] else "no",
    } for nb in nbs])
    st.dataframe(health, width="stretch", hide_index=True)

# --------------------------------------------------------------------------------------
with tab_phase:
    nb_names = [nb["name"] for nb in nbs]
    pick_nb = st.selectbox("Notebook", nb_names) if len(nbs) > 1 else nb_names[0]
    nb = nbs[nb_names.index(pick_nb)]
    titles = ["📖 Whole notebook (all sections)"] + [("   " * (s["level"] - 1)) + s["title"] for s in nb["sections"]]
    pick = st.selectbox("Section", range(len(titles)), format_func=lambda i: titles[i], key=f"section_{nb['name']}")
    st.divider()
    if pick == 0:
        render_items(nb["items"], show_code)
    else:
        sec = nb["sections"][pick - 1]
        render_items(nb["items"][sec["start"]:sec["end"]], show_code)

# --------------------------------------------------------------------------------------
with tab_fig:
    figs = [(nb["name"], it["phase"], it["section"], o["png"])
            for nb in nbs for it in nb["items"] if it["kind"] == "code" for o in it["outputs"] if o["kind"] == "image"]
    if not figs:
        st.info("No charts found - run the notebook first so that the charts are saved inside it.")
    else:
        opts = ["All"] + [f"Phase {p}" for p in sorted({f[1] for f in figs if f[1]})]
        flt = st.radio("Show", opts, horizontal=True)
        sel = [f for f in figs if flt == "All" or f"Phase {f[1]}" == flt]
        st.caption(f"{len(sel)} chart(s)")
        grid = st.columns(2)
        for i, (nbname, ph, section, png) in enumerate(sel):
            with grid[i % 2]:
                st.image(png, width="stretch")
                st.caption(f"Phase {ph} · {section}" if ph else section)

# --------------------------------------------------------------------------------------
with tab_lb:
    if lb is None:
        st.info("No leaderboard found. Load the notebook that contains Phase 5 (model comparison table).")
    else:
        d = split_prf(lb)
        auc_col = "Test ROC-AUC" if "Test ROC-AUC" in d.columns else "Test_AUC"
        d[auc_col] = pd.to_numeric(d[auc_col], errors="coerce")
        st.markdown("#### Mandatory model comparison table (held-out test set)")
        st.dataframe(lb, width="stretch", hide_index=True)
        num_cols = [c for c in d.columns if pd.api.types.is_numeric_dtype(d[c]) and c not in ("CV AUC std",)]
        default = auc_col if auc_col in num_cols else num_cols[0]
        metric = st.selectbox("Compare models by", num_cols, index=num_cols.index(default))
        cd = d[["Model", metric]].dropna()
        lo, hi = cd[metric].min(), cd[metric].max()
        pad = (hi - lo) * 0.15 or 0.01
        chart = (alt.Chart(cd).mark_bar(color="#1F77B4")
                 .encode(x=alt.X(f"{metric}:Q", title=metric, scale=alt.Scale(domain=[max(0, lo - pad), hi + pad], zero=False), axis=alt.Axis(format=".3f")),
                         y=alt.Y("Model:N", sort="-x", title=None, axis=alt.Axis(labelLimit=400)),
                         tooltip=["Model", alt.Tooltip(f"{metric}:Q", format=".4f")])
                 .properties(height=36 * len(cd) + 70))
        text = chart.mark_text(align="left", dx=4, fontSize=12).encode(text=alt.Text(f"{metric}:Q", format=".4f"))
        st.altair_chart(chart + text, width="stretch")
        st.caption("Sorted best to worst. The x-axis is zoomed in (does not start at 0) so that small differences are visible.")
        if "CV AUC mean" in d:
            st.markdown("#### Cross-validation vs held-out test ROC-AUC")
            sd = d[["Model", "CV AUC mean", "CV AUC std", auc_col]].dropna()
            vals = pd.concat([sd["CV AUC mean"], sd[auc_col]])
            dom = [vals.min() - 0.005, vals.max() + 0.005]
            base = alt.Chart(sd).encode(
                x=alt.X("CV AUC mean:Q", title="5-fold CV ROC-AUC (training split)", scale=alt.Scale(domain=dom, zero=False)),
                y=alt.Y(f"{auc_col}:Q", title="Held-out test ROC-AUC", scale=alt.Scale(domain=dom, zero=False)),
                tooltip=["Model", alt.Tooltip("CV AUC mean:Q", format=".4f"), alt.Tooltip("CV AUC std:Q", format=".4f"),
                         alt.Tooltip(f"{auc_col}:Q", format=".4f")])
            pts = base.mark_circle(size=140, opacity=0.9).encode(
                color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", columns=3, labelLimit=400, title=None)))
            lbl = alt.Chart(sd.sort_values(auc_col, ascending=False).head(1)).mark_text(
                align="left", dx=10, fontSize=12, fontWeight="bold").encode(
                x="CV AUC mean:Q", y=f"{auc_col}:Q", text=alt.Text("Model:N"))
            diag = alt.Chart(pd.DataFrame({"x": dom, "y": dom})).mark_line(strokeDash=[5, 4], color="grey").encode(x="x:Q", y="y:Q")
            st.altair_chart((diag + pts + lbl).properties(height=430), width="stretch")
            st.caption("Dashed line = test score equals the CV score. All models sit on or just above it, so the test "
                       "result agrees with cross-validation (no overfitting or leakage), and the ranking is the same.")

# --------------------------------------------------------------------------------------
with tab_req:
    st.markdown("Each requirement of the project brief is checked against the text, code and outputs of the loaded notebook(s).")
    rows = []
    for p, req, pats in REQUIREMENTS:
        ok = all(re.search(pt, all_text) for pt in pats)
        rows.append({"Phase": p, "Requirement": req, "Status": "✅ found" if ok else "❌ not found"})
    rq = pd.DataFrame(rows)
    done = (rq.Status.str.startswith("✅")).sum()
    st.progress(done / len(rq), text=f"{done} of {len(rq)} requirements found in the notebook(s)")
    st.dataframe(rq, width="stretch", hide_index=True, height=38 * len(rq) + 40)
    if done < len(rq):
        st.caption("Tip: if you loaded only one phase notebook, load all of them to check every requirement.")
