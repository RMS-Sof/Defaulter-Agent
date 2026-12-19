"""Defaulter Analysis Agent — single-file Streamlit app.

Run:  pip install streamlit pandas numpy plotly openpyxl google-genai
      streamlit run app.py

Sections: (1) analysis + Gemini logic, (2) Streamlit UI. Numbers are computed deterministically in pandas;
Gemini only narrates an (optionally anonymised) digest.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# =============================================================================
# 1 · ANALYSIS + GEMINI LOGIC
# =============================================================================
DEFAULT_MODEL = "gemini-3.8-flash"
TIERS = ["Critical", "Defaulter", "At risk", "Safe", "Insufficient data"]
TIER_COLORS = {
    "Critical": "#ef4444",
    "Defaulter": "#f97316",
    "At risk": "#eab308",
    "Safe": "#22c55e",
    "Insufficient data": "#94a3b8",
}

# --------------------------------------------------------------------------- reading
def _dedupe(cols: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for c in cols:
        if c in seen:
            seen[c] += 1
            out.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            out.append(c)
    return out


def read_tables(data: bytes, filename: str) -> dict[str, pd.DataFrame]:
    """Read every sheet; auto-detect the header row (first row that is >=60% populated)."""
    if filename.lower().endswith(".csv"):
        raw = {"Sheet1": pd.read_csv(io.BytesIO(data), header=None)}
    else:
        raw = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None)
    out: dict[str, pd.DataFrame] = {}
    for name, df in raw.items():
        df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
        if len(df) < 2:
            continue
        hdr = 0
        for i in range(min(15, len(df))):
            if df.iloc[i].notna().mean() >= 0.6:
                hdr = i
                break
        cols = []
        for j, v in enumerate(df.iloc[hdr]):
            if pd.isna(v):
                s = ""
            elif hasattr(v, "strftime"):
                s = v.strftime("%d-%b")
            else:
                s = str(v).strip()
            cols.append(s or f"col_{j}")
        body = df.iloc[hdr + 1:].copy()
        body.columns = _dedupe(cols)
        out[str(name)] = body.reset_index(drop=True)
    return out


# --------------------------------------------------------------------------- schema
RX = {
    "id": r"roll|enrol|\bprn\b|reg(\.|istration)?\s*(no|num)|seat|\bid\b|student\s*no",
    "name": r"^(?!.*(subject|course|paper)).*name",
    "att": r"attended|present|attd",
    "tot": r"total|conducted|held|delivered|lectures|classes",
    "pct": r"%|percent|attendance",
    "subj": r"subject|course|paper",
    "group": r"division|\bdiv\b|section|\bclass\b|batch|branch|\bsem|year",
}
PRESENT = {"p", "present", "pr", "1", "1.0", "od"}
ABSENT = {"a", "absent", "ab", "0", "0.0"}


@dataclass
class Schema:
    layout: str = "summary"  # "summary" (attended/total/pct per row) or "matrix" (P/A per date)
    id: str | None = None
    name: str | None = None
    att: str | None = None
    tot: str | None = None
    pct: str | None = None
    subj: str | None = None
    group: str | None = None
    matrix_cols: list[str] = field(default_factory=list)


def _pa(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    if s in PRESENT:
        return 1.0
    if s in ABSENT:
        return 0.0
    return np.nan


def _attendance_cols(df: pd.DataFrame, exclude: set) -> list[str]:
    cols = []
    for c in df.columns:
        if c in exclude:
            continue
        s = df[c].dropna().astype(str).str.strip().str.lower()
        if len(s) and s.isin(PRESENT | ABSENT).mean() >= 0.9:
            cols.append(c)
    return cols


def detect_schema(df: pd.DataFrame) -> Schema:
    cols = list(df.columns)
    used: set = set()

    def pick(rx):
        for c in cols:
            if c not in used and re.search(rx, str(c), re.I):
                used.add(c)
                return c
        return None

    s = Schema()
    s.id, s.name = pick(RX["id"]), pick(RX["name"])
    mcols = _attendance_cols(df, used)
    if len(mcols) >= 4:
        s.layout, s.matrix_cols = "matrix", mcols
        used.update(mcols)
    else:
        s.att, s.tot, s.pct = pick(RX["att"]), pick(RX["tot"]), pick(RX["pct"])
    s.subj, s.group = pick(RX["subj"]), pick(RX["group"])
    return s


# --------------------------------------------------------------------------- normalise
def _streaks(arr) -> tuple[int, int]:
    cur = mx = 0
    for v in arr:
        if v == 0:
            cur += 1
            mx = max(mx, cur)
        elif v == 1:
            cur = 0
    return cur, mx  # trailing (most recent) run, longest run


def normalize(df: pd.DataFrame, s: Schema) -> tuple[pd.DataFrame, bool]:
    """Return (long frame: student_id, name, subject, group, attended, total, recent_abs), counts_ok."""
    df = df.copy()
    n = len(df)
    ident = df[s.id].astype(str).str.strip() if s.id else None
    nm = df[s.name].astype(str).str.strip() if s.name else None
    if ident is None:
        ident = nm if nm is not None else pd.Series([f"R{i+1}" for i in range(n)], index=df.index)
    if nm is None:
        nm = ident
    out = pd.DataFrame({"student_id": ident, "name": nm})
    out["group"] = df[s.group].astype(str).str.strip() if s.group else "—"
    out["subject"] = df[s.subj].astype(str).str.strip() if s.subj else "Overall"
    counts_ok = True
    if s.layout == "matrix":
        m = df[s.matrix_cols].apply(lambda c: c.map(_pa))
        out["attended"] = (m == 1).sum(axis=1).astype(float)
        out["total"] = m.notna().sum(axis=1).astype(float)
        st = [_streaks(r) for r in m.to_numpy()]
        out["recent_abs"] = [a for a, _ in st]
        out["max_abs"] = [b for _, b in st]
    else:
        num = lambda c: pd.to_numeric(df[c].astype(str).str.replace("%", "", regex=False), errors="coerce")
        out["recent_abs"] = np.nan
        out["max_abs"] = np.nan
        if s.att and s.tot:
            out["attended"], out["total"] = num(s.att), num(s.tot)
        elif s.pct:
            p = num(s.pct)
            if p.dropna().max() <= 1.0:
                p = p * 100
            out["attended"], out["total"] = p, 100.0
            counts_ok = False
        else:
            raise ValueError("Could not find attended/total or percentage columns; use the column mapping.")
    bad = out["student_id"].str.lower().str.match(r"^(total|average|avg|nan|none)\b|^$") | out["total"].isna() | (out["total"] <= 0)
    return out[~bad].reset_index(drop=True), counts_ok


# --------------------------------------------------------------------------- analysis
@dataclass
class Params:
    threshold: float = 75.0
    critical: float = 60.0
    margin: float = 5.0
    min_sessions: int = 10
    streak_n: int = 4
    rule: str = "Overall attendance"  # or "Any subject below threshold"
    remaining: int = 0


def classes_to_recover(att, tot, th_pct):
    th = th_pct / 100
    need = np.ceil((th * tot - att) / (1 - th))
    return np.where(att / tot * 100 >= th_pct, 0, np.maximum(need, 0))


def bunk_budget(att, tot, th_pct):
    th = th_pct / 100
    return np.where(att / tot * 100 >= th_pct, np.floor(att / th - tot), 0)


def analyze(norm: pd.DataFrame, p: Params, counts_ok: bool = True) -> pd.DataFrame:
    n = norm.copy()
    n["pct"] = 100 * n["attended"] / n["total"]
    g = n.groupby("student_id", sort=False)
    stu = g.agg(name=("name", "first"), group=("group", "first"), attended=("attended", "sum"),
                total=("total", "sum"), recent_abs=("recent_abs", "max"), max_abs=("max_abs", "max"),
                subjects=("subject", "nunique"))
    stu["pct"] = 100 * stu["attended"] / stu["total"]
    stu["min_subject_pct"] = g["pct"].min()
    idx = n.loc[n.groupby("student_id")["pct"].idxmin()].set_index("student_id")
    stu["weakest_subject"] = idx["subject"].reindex(stu.index)
    stu["subjects_below"] = (n["pct"] < p.threshold).groupby(n["student_id"]).sum()
    basis = stu["pct"] if p.rule.startswith("Overall") else stu["min_subject_pct"]
    stu["basis_pct"] = basis
    streak_hit = stu["recent_abs"].fillna(0) >= p.streak_n
    tier = np.select(
        [stu["total"] < p.min_sessions, basis < p.critical, basis < p.threshold,
         (basis < p.threshold + p.margin) | streak_hit],
        ["Insufficient data", "Critical", "Defaulter", "At risk"], default="Safe")
    stu["tier"] = pd.Categorical(tier, categories=TIERS, ordered=True)
    stu["defaulter"] = stu["tier"].isin(["Critical", "Defaulter"])
    if counts_ok:
        stu["classes_to_recover"] = classes_to_recover(stu["attended"], stu["total"], p.threshold)
        stu["bunk_budget"] = bunk_budget(stu["attended"], stu["total"], p.threshold)
    else:
        stu["classes_to_recover"] = np.nan
        stu["bunk_budget"] = np.nan
    rec = []
    for t, need in zip(stu["tier"], stu["classes_to_recover"]):
        if t not in ("Critical", "Defaulter") or np.isnan(need) or p.remaining <= 0:
            rec.append("—")
        else:
            rec.append("Recoverable" if need <= p.remaining else "Unrecoverable")
    stu["recovery"] = rec
    risk = np.interp(basis, [p.critical, p.threshold, p.threshold + p.margin, 100], [100, 60, 25, 0])
    risk = risk + np.minimum(15, 3 * np.maximum(0, stu["recent_abs"].fillna(0) - 1))
    stu["risk"] = np.clip(risk, 0, 100).round(0)
    stu.loc[stu["tier"] == "Insufficient data", "risk"] = np.nan

    def why(r):
        out = []
        if r["basis_pct"] < p.threshold:
            lab = "Overall" if p.rule.startswith("Overall") else f"{r['weakest_subject']}"
            out.append(f"{lab} {r['basis_pct']:.1f}% < {p.threshold:g}%")
        elif r["basis_pct"] < p.threshold + p.margin:
            out.append(f"within {p.margin:g} pts of threshold")
        if (r["recent_abs"] or 0) >= p.streak_n:
            out.append(f"{int(r['recent_abs'])} recent consecutive absences")
        return "; ".join(out)

    stu["reason"] = stu.apply(why, axis=1)
    return stu.reset_index().sort_values(["tier", "risk"], ascending=[True, False]).reset_index(drop=True)


def subject_table(norm: pd.DataFrame, p: Params) -> pd.DataFrame:
    n = norm.assign(pct=100 * norm["attended"] / norm["total"])
    t = n.groupby("subject").agg(students=("student_id", "nunique"), mean_pct=("pct", "mean"),
                                 median_pct=("pct", "median"),
                                 below=("pct", lambda s: (s < p.threshold).mean() * 100)).round(1)
    return t.rename(columns={"below": "% below threshold"}).sort_values("mean_pct")


def sensitivity(stu: pd.DataFrame, lo=40, hi=95) -> pd.DataFrame:
    xs = np.arange(lo, hi + 1)
    return pd.DataFrame({"threshold": xs, "defaulters": [(stu["basis_pct"] < x).sum() for x in xs]})


# --------------------------------------------------------------------------- digest / privacy
def token(sid: str, salt: str) -> str:
    return "S" + hashlib.sha1(f"{salt}{sid}".encode()).hexdigest()[:5]


def build_digest(stu: pd.DataFrame, norm: pd.DataFrame, p: Params, anonymize: bool, salt: str = "da"):
    mapping: dict[str, str] = {}
    ref = {}
    for sid, nm in zip(stu["student_id"], stu["name"]):
        r = token(sid, salt) if anonymize else str(sid)
        ref[sid] = r
        mapping[r] = f"{nm} ({sid})"
    tiers = stu["tier"].value_counts().reindex(TIERS).fillna(0).astype(int).to_dict()
    d = {
        "parameters": {"threshold_pct": p.threshold, "critical_pct": p.critical, "at_risk_margin": p.margin,
                       "min_sessions": p.min_sessions, "recent_absence_streak": p.streak_n,
                       "rule": p.rule, "remaining_sessions": p.remaining},
        "n_students": int(len(stu)),
        "tier_counts": tiers,
        "defaulter_rate_pct": round(100 * stu["defaulter"].mean(), 1),
        "overall_pct": {k: round(float(v), 1) for k, v in stu["pct"].describe(percentiles=[.1, .5, .9])
                        [["mean", "10%", "50%", "90%"]].items()},
        "by_group": (stu.groupby("group")["defaulter"].agg(["size", "mean"]).assign(mean=lambda x: (x["mean"] * 100).round(1))
                     .rename(columns={"size": "n", "mean": "defaulter_pct"}).head(15).reset_index().to_dict("records")),
        "by_subject": subject_table(norm, p).head(15).reset_index().to_dict("records"),
        "top_risk": [
            {"ref": ref[r.student_id], "group": r.group, "pct": round(r.pct, 1), "tier": str(r.tier),
             "weakest_subject": r.weakest_subject, "min_subject_pct": round(r.min_subject_pct, 1),
             "recent_absences": None if pd.isna(r.recent_abs) else int(r.recent_abs),
             "classes_to_recover": None if pd.isna(r.classes_to_recover) else int(r.classes_to_recover),
             "recovery": r.recovery}
            for r in stu[stu["tier"].isin(["Critical", "Defaulter", "At risk"])].head(25).itertuples()
        ],
    }
    return d, mapping, ref


def deanon(text: str, mapping: dict[str, str]) -> str:
    for k in sorted(mapping, key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(k)}\b", mapping[k], text)
    return text


# --------------------------------------------------------------------------- Gemini
SYSTEM = ("You are an academic-advising analytics agent for an engineering college. You reason only from the "
          "JSON data given. Never invent numbers; if something cannot be determined from the data, say so. "
          "Distinguish observations from hypotheses. Be concise, structured and non-punitive in tone.")


def ask(api_key: str, model: str, prompt: str, system: str = SYSTEM, temperature: float = 0.3) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    cfg = types.GenerateContentConfig(system_instruction=system, temperature=temperature)
    last = None
    for attempt in range(3):
        try:
            return client.models.generate_content(model=model, contents=prompt, config=cfg).text or ""
        except Exception as e:  # free tier: 429 / 503 are common
            last = e
            if any(k in str(e) for k in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")):
                time.sleep(2 ** (attempt + 1))
                continue
            break
    raise RuntimeError(f"Gemini request failed: {last}")


def cohort_report(api_key, model, digest) -> str:
    prompt = ("Analyse this attendance digest and write a report in Markdown with sections: "
              "1. Key findings (with the exact figures), 2. Patterns by group/subject, "
              "3. Hypotheses for causes (label as hypotheses), 4. Prioritised intervention plan "
              "(who first, what action, by when), 5. Data caveats.\n\nDATA:\n" + json.dumps(digest, default=str))
    return ask(api_key, model, prompt)


def counselling_note(api_key, model, row: dict, params: dict) -> str:
    prompt = ("Write a supportive counselling note (max 120 words) for a mentor to use with this student, "
              "plus 3 concrete action steps. Do not speculate about personal circumstances.\n\n"
              f"STUDENT:\n{json.dumps(row, default=str)}\nRULES:\n{json.dumps(params)}")
    return ask(api_key, model, prompt)


def chat_answer(api_key, model, history: list[dict], question: str, digest: dict) -> str:
    convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-8:])
    prompt = (f"DATA DIGEST:\n{json.dumps(digest, default=str)}\n\nCONVERSATION:\n{convo}\n\nUSER: {question}\n"
              "Answer using only the digest. If it lacks the needed detail, say what extra analysis is needed.")
    return ask(api_key, model, prompt)


# --------------------------------------------------------------------------- demo data
def demo_frame(n: int = 60, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    subjects = ["Data Structures", "DBMS", "Operating Systems", "Computer Networks", "Maths-III"]
    rows = []
    for i in range(n):
        base = np.clip(rng.normal(0.80, 0.12), 0.35, 1.0)
        div = "A" if i < n // 2 else "B"
        for s in subjects:
            tot = int(rng.integers(28, 40))
            p = np.clip(base + rng.normal(0, 0.06) - (0.08 if s == "Maths-III" and div == "B" else 0), 0.2, 1)
            rows.append({"Roll No": f"IT{2201 + i}", "Student Name": f"Student {i + 1:02d}", "Division": div,
                         "Subject": s, "Lectures Attended": int(round(p * tot)), "Total Lectures": tot})
    return pd.DataFrame(rows)


# =============================================================================
# 2 · STREAMLIT UI
# =============================================================================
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

COL = TIER_COLORS


def kpi(label, value, sub="", color="#6366f1"):
    return (f'<div class="kpi" style="border-top:3px solid {color}"><div class="kpi-l">{label}</div>'
            f'<div class="kpi-v">{value}</div><div class="kpi-s">{sub}</div></div>')


@st.cache_data(show_spinner=False)
def load(data: bytes, name: str):
    return read_tables(data, name)


# =========================================================== SIDEBAR (navigation / inputs)
with st.sidebar:
    st.markdown('<div class="brand">🎯 <b>Defaulter Agent</b><br><span>Attendance analytics · Gemini reasoning</span></div>',
                unsafe_allow_html=True)

    st.markdown("##### 1 · Gemini API")
    api_key = st.text_input("API key (free tier)", type="password", value=os.getenv("GEMINI_API_KEY", ""),
                            help="Create one at aistudio.google.com/apikey. Kept in session memory only.")
    model = st.text_input("Model", value=DEFAULT_MODEL, help="Any free-tier Gemini model id.")
    anonymize = st.toggle("Anonymise identities before sending", True,
                          help="Replaces names/IDs by hashed tokens in the data sent to Gemini; restored locally.")

    st.markdown("##### 2 · Attendance sheet")
    up = st.file_uploader("Excel / CSV", type=["xlsx", "xls", "csv"], label_visibility="collapsed")
    demo = st.checkbox("Use demo data", value=False)

    tables, sheet = {}, None
    if up is not None:
        tables = load(up.getvalue(), up.name)
    elif demo:
        tables = {"Demo": demo_frame()}
    schema = None
    if tables:
        sheet = st.selectbox("Sheet", list(tables))
        df = tables[sheet]
        auto = detect_schema(df)
        with st.expander("Column mapping (auto-detected)"):
            layout = st.radio("Layout", ["summary", "matrix"], index=["summary", "matrix"].index(auto.layout),
                              horizontal=True, help="summary: attended/total or % per row · matrix: P/A per date column")
            opts = ["—"] + list(df.columns)
            sel = lambda lab, v: (lambda r: None if r == "—" else r)(
                st.selectbox(lab, opts, index=opts.index(v) if v in opts else 0, key=f"map_{lab}_{sheet}"))
            schema = Schema(layout=layout, id=sel("Student ID", auto.id), name=sel("Name", auto.name),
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
    params = Params(float(th), float(crit), float(margin), int(min_sess), int(streak_n), rule, int(remaining))

# =========================================================== MAIN
st.markdown('<div class="hero"><h2>Defaulter Analysis Agent by Prof. Rahul M. Samant</h2>'
            '<p>Deterministic attendance analytics, explained and acted on by Gemini.</p></div>', unsafe_allow_html=True)

if not tables or schema is None:
    st.info("Upload an attendance workbook in the sidebar (or tick **Use demo data**), set your parameters, "
            "and add a Gemini key to enable the AI tabs.")
    st.markdown("""**Accepted layouts**
- *Summary*: one row per student (or student × subject) with attended / total or a percentage column.
- *Matrix*: one row per student, one column per date, cells `P` / `A`.""")
    st.stop()

try:
    norm, counts_ok = normalize(df, schema)
    stu = analyze(norm, params, counts_ok)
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

digest, mapping, ref = build_digest(stu, norm, params, anonymize)
tabs = st.tabs(["📊 Overview", "🎓 Students", "📚 Subjects & groups", "✨ AI insights", "💬 Ask the agent", "⬇️ Export"])

# ---------------- Overview
with tabs[0]:
    c1, c2 = st.columns([1, 2])
    d = stu["tier"].value_counts().reindex(TIERS).dropna().reset_index()
    d.columns = ["tier", "n"]
    fig = px.pie(d, names="tier", values="n", hole=.6, color="tier", color_discrete_map=COL)
    fig.update_layout(margin=dict(t=30, b=0, l=0, r=0), title="Tier distribution", legend_orientation="h")
    c1.plotly_chart(fig, width="stretch")
    fig = px.histogram(stu, x="pct", nbins=25, color="tier", color_discrete_map=COL, category_orders={"tier": TIERS})
    fig.add_vline(x=params.threshold, line_dash="dash", annotation_text=f"threshold {params.threshold:g}%")
    fig.update_layout(margin=dict(t=30, b=0), title="Attendance distribution", xaxis_title="Overall %", yaxis_title="Students", bargap=.05)
    c2.plotly_chart(fig, width="stretch")

    c3, c4 = st.columns(2)
    s = sensitivity(stu)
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
    tsel = f1.multiselect("Tier", TIERS, default=["Critical", "Defaulter", "At risk"])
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
    sub = subject_table(norm, params)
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
                    st.session_state["report"] = deanon(cohort_report(api_key, model, digest), mapping)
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
                        st.markdown(deanon(counselling_note(api_key, model, row, digest["parameters"]), mapping))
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
                        ans = deanon(chat_answer(api_key, model, hist, prompt, digest), mapping)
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
        subject_table(norm, params).to_excel(xw, "Subject-wise")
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
