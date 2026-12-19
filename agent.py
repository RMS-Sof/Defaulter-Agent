"""Core logic for the Defaulter Analysis Agent.

Pipeline: read workbook -> detect schema -> normalise -> tier students -> (optional) Gemini reasoning.
All numeric analysis is deterministic (pandas); Gemini is used only for narrative reasoning on a
compact, optionally anonymised digest, never for computing the figures.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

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
