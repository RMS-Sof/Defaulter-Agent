"""Defaulter Analysis Agent — Streamlit UI.  Run:  streamlit run app.py"""
import io
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import agent as ag

st.set_page_config(page_title="Defaulter Agent", page_icon="🎯", layout="wide")

st.markdown("""
<style>
.block-container{padding-top:1.2rem;max-width:1400px}
[data-testid=stSidebar]{background:linear-gradient(180deg,#0f172a 0%,#1e1b4b 100%)}
[data-testid=stSidebar] *{color:#e2e8f0}
[data-testid=stSidebar] input,[data-testid=stSidebar] [data-baseweb=select] *{color:#0f172a!important}
.brand{font-size:1.25rem;line-height:1.2;padding:.2rem 0 .6rem}
.brand span{font-size:.75rem;opacity:.7}
.hero{background:linear-gradient(120deg,#4f46e5,#7c3aed 55%,#db2777);border-radius:16px;padding:1.3rem 1.6rem;color:#fff;margin-bottom:1rem}
.hero h2{margin:0;color:#fff}.hero p{margin:.2rem 0 0;opacity:.85}
.kpi{background:var(--secondary-background-color);border-radius:12px;padding:.8rem 1rem}
.kpi-l{font-size:.72rem;text-transform:uppercase;letter-spacing:.06em;opacity:.7}
.kpi-v{font-size:1.8rem;font-weight:700;line-height:1.2}.kpi-s{font-size:.75rem;opacity:.65}
</style>""", unsafe_allow_html=True)

COL = ag.TIER_COLORS


def kpi(label, value, sub="", color="#6366f1"):
    return (f'<div class="kpi" style="border-top:3px solid {color}"><div class="kpi-l">{label}</div>'
            f'<div class="kpi-v">{value}</div><div class="kpi-s">{sub}</div></div>')


@st.cache_data(show_spinner=False)
def load(data: bytes, name: str):
    return ag.read_tables(data, name)


# =========================================================== SIDEBAR (navigation / inputs)
with st.sidebar:
    st.markdown('<div class="brand">🎯 <b>Defaulter Agent</b><br><span>Attendance analytics · Gemini reasoning</span></div>',
                unsafe_allow_html=True)

    st.markdown("##### 1 · Gemini API")
    api_key = st.text_input("API key (free tier)", type="password", value=os.getenv("GEMINI_API_KEY", ""),
                            help="Create one at aistudio.google.com/apikey. Kept in session memory only.")
    model = st.text_input("Model", value=ag.DEFAULT_MODEL, help="Any free-tier Gemini model id.")
    anonymize = st.toggle("Anonymise identities before sending", True,
                          help="Replaces names/IDs by hashed tokens in the data sent to Gemini; restored locally.")

    st.markdown("##### 2 · Attendance sheet")
    up = st.file_uploader("Excel / CSV", type=["xlsx", "xls", "csv"], label_visibility="collapsed")
    demo = st.checkbox("Use demo data", value=False)

    tables, sheet = {}, None
    if up is not None:
        tables = load(up.getvalue(), up.name)
    elif demo:
        tables = {"Demo": ag.demo_frame()}
    schema = None
    if tables:
        sheet = st.selectbox("Sheet", list(tables))
        df = tables[sheet]
        auto = ag.detect_schema(df)
        with st.expander("Column mapping (auto-detected)"):
            layout = st.radio("Layout", ["summary", "matrix"], index=["summary", "matrix"].index(auto.layout),
                              horizontal=True, help="summary: attended/total or % per row · matrix: P/A per date column")
            opts = ["—"] + list(df.columns)
            sel = lambda lab, v: (lambda r: None if r == "—" else r)(
                st.selectbox(lab, opts, index=opts.index(v) if v in opts else 0, key=f"map_{lab}_{sheet}"))
            schema = ag.Schema(layout=layout, id=sel("Student ID", auto.id), name=sel("Name", auto.name),
                               group=sel("Class / division", auto.group), subj=sel("Subject", auto.subj))
            if layout == "matrix":
                schema.matrix_cols = st.multiselect("Date columns", list(df.columns), default=auto.matrix_cols)
            else:
                schema.att, schema.tot, schema.pct = (sel("Attended", auto.att), sel("Total held", auto.tot),
                                                      sel("Percentage", auto.pct))

    st.markdown("##### 3 · Defaulter parameters")
    th = st.slider("Defaulter threshold (%)", 50, 90, 75)
    crit = st.slider("Critical below (%)", 20, th - 1, min(60, th - 1))
    margin = st.slider("At-risk margin (pts above threshold)", 0, 15, 5)
    min_sess = st.number_input("Min. sessions for a valid verdict", 0, 100, 10)
    streak_n = st.number_input("Recent consecutive absences to flag", 1, 15, 4, help="Matrix layout only")
    rule = st.radio("Basis", ["Overall attendance", "Any subject below threshold"])
    remaining = st.number_input("Sessions remaining in term (0 = unknown)", 0, 300, 0,
                                help="Enables the recoverable / unrecoverable verdict.")
    params = ag.Params(float(th), float(crit), float(margin), int(min_sess), int(streak_n), rule, int(remaining))

# =========================================================== MAIN
st.markdown('<div class="hero"><h2>Defaulter Analysis Agent by Prof. Rahul M. Samant.</h2>'
            '<p>Deterministic attendance analytics, explained and acted on by Gemini.</p></div>', unsafe_allow_html=True)

if not tables or schema is None:
    st.info("Upload an attendance workbook in the sidebar (or tick **Use demo data**), set your parameters, "
            "and add a Gemini key to enable the AI tabs.")
    st.markdown("""**Accepted layouts**
- *Summary*: one row per student (or student × subject) with attended / total or a percentage column.
- *Matrix*: one row per student, one column per date, cells `P` / `A`.""")
    st.stop()

try:
    norm, counts_ok = ag.normalize(df, schema)
    stu = ag.analyze(norm, params, counts_ok)
except Exception as e:
    st.error(f"Could not analyse this sheet: {e}")
    st.stop()
if stu.empty:
    st.warning("No valid rows after cleaning. Check the column mapping.")
    st.stop()
if not counts_ok:
    st.warning("Only percentages were found; session counts are unavailable, so recovery estimates are disabled.")

n = len(stu)
cnt = stu["tier"].value_counts()
k = st.columns(5)
k[0].markdown(kpi("Students", n, f"{stu['subjects'].max()} subject(s)"), unsafe_allow_html=True)
k[1].markdown(kpi("Defaulters", int(stu["defaulter"].sum()), f"{100*stu['defaulter'].mean():.1f}% of cohort", COL["Defaulter"]), unsafe_allow_html=True)
k[2].markdown(kpi("Critical", int(cnt.get("Critical", 0)), f"below {params.critical:g}%", COL["Critical"]), unsafe_allow_html=True)
k[3].markdown(kpi("At risk", int(cnt.get("At risk", 0)), "watch-list", COL["At risk"]), unsafe_allow_html=True)
k[4].markdown(kpi("Mean attendance", f"{stu['pct'].mean():.1f}%", f"median {stu['pct'].median():.1f}%", "#6366f1"), unsafe_allow_html=True)
st.write("")

digest, mapping, ref = ag.build_digest(stu, norm, params, anonymize)
tabs = st.tabs(["📊 Overview", "🎓 Students", "📚 Subjects & groups", "✨ AI insights", "💬 Ask the agent", "⬇️ Export"])

# ---------------- Overview
with tabs[0]:
    c1, c2 = st.columns([1, 2])
    d = stu["tier"].value_counts().reindex(ag.TIERS).dropna().reset_index()
    d.columns = ["tier", "n"]
    fig = px.pie(d, names="tier", values="n", hole=.6, color="tier", color_discrete_map=COL)
    fig.update_layout(margin=dict(t=30, b=0, l=0, r=0), title="Tier distribution", legend_orientation="h")
    c1.plotly_chart(fig, width="stretch")
    fig = px.histogram(stu, x="pct", nbins=25, color="tier", color_discrete_map=COL, category_orders={"tier": ag.TIERS})
    fig.add_vline(x=params.threshold, line_dash="dash", annotation_text=f"threshold {params.threshold:g}%")
    fig.update_layout(margin=dict(t=30, b=0), title="Attendance distribution", xaxis_title="Overall %", yaxis_title="Students", bargap=.05)
    c2.plotly_chart(fig, width="stretch")

    c3, c4 = st.columns(2)
    s = ag.sensitivity(stu)
    fig = px.line(s, x="threshold", y="defaulters", markers=True)
    fig.add_vline(x=params.threshold, line_dash="dash")
    fig.update_layout(title="Threshold sensitivity — defaulters if the cut-off were…", margin=dict(t=40, b=0))
    c3.plotly_chart(fig, width="stretch")
    if counts_ok:
        dd = stu[stu["classes_to_recover"] > 0]
        fig = px.scatter(dd, x="pct", y="classes_to_recover", color="tier", color_discrete_map=COL,
                         hover_data=["student_id", "name"], size_max=10)
        if params.remaining > 0:
            fig.add_hline(y=params.remaining, line_dash="dot", annotation_text="sessions remaining")
        fig.update_layout(title="Recovery map — consecutive classes needed to reach threshold", margin=dict(t=40, b=0),
                          xaxis_title="Current %", yaxis_title="Classes needed")
        c4.plotly_chart(fig, width="stretch")

# ---------------- Students
with tabs[1]:
    f1, f2, f3 = st.columns([2, 2, 3])
    tsel = f1.multiselect("Tier", ag.TIERS, default=["Critical", "Defaulter", "At risk"])
    groups = sorted(stu["group"].unique())
    gsel = f2.multiselect("Class / division", groups, default=groups)
    q = f3.text_input("Search name / ID")
    v = stu[stu["tier"].isin(tsel) & stu["group"].isin(gsel)]
    if q:
        v = v[v["name"].str.contains(q, case=False, na=False) | v["student_id"].str.contains(q, case=False, na=False)]
    cols = ["student_id", "name", "group", "attended", "total", "pct", "tier", "risk", "weakest_subject", "min_subject_pct",
            "recent_abs", "classes_to_recover", "bunk_budget", "recovery", "reason"]
    st.caption(f"{len(v)} of {n} students · *risk* is a 0–100 composite of proximity to threshold and recent absences · "
               "*bunk budget* = further absences that keep a safe student above the threshold")
    st.dataframe(
        v[cols].assign(pct=v["pct"].round(1), min_subject_pct=v["min_subject_pct"].round(1)),
        width="stretch", hide_index=True, height=520,
        column_config={"pct": st.column_config.ProgressColumn("Overall %", min_value=0, max_value=100, format="%.1f"),
                       "risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d"),
                       "student_id": "ID", "name": "Name", "group": "Class", "attended": "Attended", "total": "Held",
                       "tier": "Tier", "weakest_subject": "Weakest subject", "min_subject_pct": "Weakest %",
                       "recent_abs": "Recent abs.", "classes_to_recover": "To recover", "bunk_budget": "Bunk budget",
                       "recovery": "Recovery", "reason": "Why flagged"})

# ---------------- Subjects & groups
with tabs[2]:
    sub = ag.subject_table(norm, params)
    c1, c2 = st.columns(2)
    fig = px.bar(sub.reset_index(), x="mean_pct", y="subject", orientation="h", color="% below threshold",
                 color_continuous_scale="OrRd", text="mean_pct")
    fig.add_vline(x=params.threshold, line_dash="dash")
    fig.update_layout(title="Mean attendance by subject", margin=dict(t=40, b=0), yaxis_title=None)
    c1.plotly_chart(fig, width="stretch")
    c2.dataframe(sub, width="stretch")
    if norm["subject"].nunique() > 1:
        top = stu.head(25)["student_id"]
        hm = (norm.assign(pct=100 * norm["attended"] / norm["total"]).query("student_id in @top")
              .pivot_table(index="name", columns="subject", values="pct"))
        fig = px.imshow(hm, color_continuous_scale="RdYlGn", zmin=40, zmax=100, aspect="auto", text_auto=".0f")
        fig.update_layout(title="Heatmap — 25 highest-risk students × subject (%)", margin=dict(t=40, b=0))
        st.plotly_chart(fig, width="stretch")
    if stu["group"].nunique() > 1:
        g = stu.groupby("group").agg(students=("student_id", "size"), mean_pct=("pct", "mean"),
                                     defaulter_pct=("defaulter", lambda s: 100 * s.mean())).round(1)
        st.markdown("**By class / division**")
        st.dataframe(g, width="stretch")

# ---------------- AI insights
with tabs[3]:
    if not api_key:
        st.info("Add a Gemini API key in the sidebar to enable AI insights.")
    else:
        st.caption("Gemini receives an aggregate digest" + (" with hashed student tokens." if anonymize else
                   " **including real student identifiers** (anonymisation is off)."))
        if st.button("Generate cohort report", type="primary"):
            with st.spinner("Gemini is analysing…"):
                try:
                    st.session_state["report"] = ag.deanon(ag.cohort_report(api_key, model, digest), mapping)
                except Exception as e:
                    st.error(str(e))
        if st.session_state.get("report"):
            st.markdown(st.session_state["report"])
        st.divider()
        cand = stu[stu["tier"].isin(["Critical", "Defaulter", "At risk"])]
        if len(cand):
            pick = st.selectbox("Counselling note for", cand["student_id"],
                                format_func=lambda i: f"{stu.set_index('student_id').loc[i, 'name']} ({i})")
            if st.button("Draft counselling note"):
                r = stu.set_index("student_id").loc[pick]
                row = {"ref": ref[pick], "pct": round(r.pct, 1), "tier": str(r.tier), "weakest_subject": r.weakest_subject,
                       "weakest_pct": round(r.min_subject_pct, 1), "recent_absences": None if pd.isna(r.recent_abs) else int(r.recent_abs),
                       "classes_to_recover": None if pd.isna(r.classes_to_recover) else int(r.classes_to_recover),
                       "recovery": r.recovery}
                with st.spinner("Drafting…"):
                    try:
                        st.markdown(ag.deanon(ag.counselling_note(api_key, model, row, digest["parameters"]), mapping))
                    except Exception as e:
                        st.error(str(e))

# ---------------- Chat
with tabs[4]:
    if not api_key:
        st.info("Add a Gemini API key in the sidebar to chat with the agent.")
    else:
        hist = st.session_state.setdefault("chat", [])
        for m in hist:
            st.chat_message(m["role"]).markdown(m["content"])
        if prompt := st.chat_input("e.g. Which subject drives defaulters in Division B?"):
            st.chat_message("user").markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("…"):
                    try:
                        ans = ag.deanon(ag.chat_answer(api_key, model, hist, prompt, digest), mapping)
                    except Exception as e:
                        ans = f"⚠️ {e}"
                st.markdown(ans)
            hist += [{"role": "user", "content": prompt}, {"role": "assistant", "content": ans}]

# ---------------- Export
with tabs[5]:
    buf = io.BytesIO()
    out = stu.drop(columns=["defaulter"]).assign(tier=stu["tier"].astype(str))
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        out[out["tier"].isin(["Critical", "Defaulter"])].to_excel(xw, "Defaulters", index=False)
        out[out["tier"] == "At risk"].to_excel(xw, "At risk", index=False)
        out.to_excel(xw, "All students", index=False)
        ag.subject_table(norm, params).to_excel(xw, "Subject-wise")
        pd.DataFrame(vars(params).items(), columns=["parameter", "value"]).to_excel(xw, "Parameters", index=False)
        for ws in xw.book.worksheets:
            for c in ws.columns:
                ws.column_dimensions[c[0].column_letter].width = min(34, max(10, max(len(str(x.value or "")) for x in c[:50]) + 2))
    st.download_button("Download analysis workbook (.xlsx)", buf.getvalue(), "defaulter_analysis.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
    st.download_button("Download defaulters (.csv)", out[out["tier"].isin(["Critical", "Defaulter"])].to_csv(index=False),
                       "defaulters.csv", "text/csv")
    if st.session_state.get("report"):
        st.download_button("Download AI report (.md)", st.session_state["report"], "ai_report.md")
