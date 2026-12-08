import os, json, hashlib, io
from pathlib import Path
import pandas as pd
import streamlit as st
import time, base64
from google import genai
from google.genai import types
import core

def _secret(k):
    try: return st.secrets[k]
    except Exception: return os.getenv(k)
MODEL = _secret("GEMINI_MODEL") or "gemini-3.5-flash-lite"  # free-tier friendly; override in Secrets
FALLBACKS = [m for m in ("gemini-3.1-flash-lite", "gemini-3.5-flash") if m != MODEL]
HERE = Path(__file__).parent
CACHE = HERE / ".cache"; CACHE.mkdir(exist_ok=True)
APP_NAME = "QuoteLens"  # change this one line to rename the tool
st.set_page_config(page_title=f"{APP_NAME} | RFx to award", layout="wide")

try: KEY = st.secrets["GEMINI_API_KEY"]
except Exception: KEY = os.getenv("GEMINI_API_KEY")
if not KEY: st.error("Set GEMINI_API_KEY (Streamlit secrets or env var)."); st.stop()
client = genai.Client(api_key=KEY)


def gen(contents, system=None, tools=None, json_out=False):
    """One Gemini call with retry on rate limits (free tier is ~10 requests/min)."""
    cfg = types.GenerateContentConfig(system_instruction=system, tools=tools, temperature=0.1, max_output_tokens=24000,
                                      response_mime_type="application/json" if json_out else None,
                                      automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=8) if tools else None)
    last = None
    for model in [MODEL] + FALLBACKS:
        for i in range(3):
            try: return client.models.generate_content(model=model, contents=contents, config=cfg).text or ""
            except Exception as e:
                last = e; msg = str(e)
                if "404" in msg or "NOT_FOUND" in msg: break  # retired/unavailable model: try the next one
                if "429" in msg or "503" in msg or "UNAVAILABLE" in msg or "RESOURCE_EXHAUSTED" in msg:
                    if i < 2: time.sleep(15 * (i + 1)); continue  # brief wait, then retry the same model
                    break  # still busy/limited: fall through to the next model
                raise
    raise last


def to_parts(blocks):
    return [types.Part(text=b["text"]) if b["type"] == "text" else
            types.Part.from_bytes(data=base64.b64decode(b["source"]["data"]), mime_type=b["source"]["media_type"]) for b in blocks]


def hist_of(msgs, key):
    return [types.Content(role="user" if m["role"] == "user" else "model", parts=[types.Part(text=m[key])]) for m in msgs]

S = st.session_state
S.setdefault("rfx", json.loads((HERE / "rfx_seed.json").read_text()) if (HERE / "rfx_seed.json").exists() else {"category": "", "lines": [], "questionnaire": [], "terms": {}})
S["rfx"].setdefault("gate_questions", [0, 2])
for k, v in dict(copilot=[], recs={}, analyst=[], ref="", sent=False, last_result=None, last_fig=None, errors={}).items(): S.setdefault(k, v)

st.sidebar.title(APP_NAME)
st.sidebar.caption("From RFx to a defensible award")
page = st.sidebar.radio("Flow", ["1 · RFx co-pilot", "2 · Vendor inbox", "3 · Comparison", "4 · Analyst"])
st.sidebar.subheader("Buyer assumptions")
fx = st.sidebar.number_input("INR per USD (vendor didn't state one)", 50.0, 150.0, 88.0, 0.5)
freight_pct = st.sidebar.number_input("Freight estimate, % of goods (for freight-extra vendors)", 0.0, 20.0, 4.0, 0.5)
apply_rebate = st.sidebar.checkbox("Apply conditional rebates when threshold is met", False)
st.sidebar.caption("Every assumption above is applied in code and shown to the analyst agent.")


def frames(): return core.build_frames(S["rfx"], S["recs"], fx, freight_pct, apply_rebate)


# ---------------- 1. RFx co-pilot ----------------
if page.startswith("1"):
    st.header("Talk the RFx into existence")
    st.caption("Describe what you need; the co-pilot edits the structured RFx on the right.")
    left, right = st.columns([3, 2])
    with left:
        for m in S["copilot"]:
            if isinstance(m["content"], str): st.chat_message(m["role"]).write(m["content"])
        if p := st.chat_input("e.g. 'Drop line 3 and add a question on water-based inks'"):
            S["copilot"].append({"role": "user", "content": p})
            sysmsg = ("You are an RFx co-pilot for an Indian category buyer. Current RFx JSON:\n" + json.dumps(S["rfx"], ensure_ascii=False) +
                      "\nWhen the buyer asks for a change, return JSON {\"reply\": \"...\", \"rfx\": <the FULL updated RFx object with keys category, lines[no,name,qty,uom], questionnaire, gate_questions, terms; or null if unchanged>}. In reply say briefly what changed and flag gaps "
                      "(missing specs, ambiguous units, unclear quantities). Ask at most one question.")
            out = core.jparse(gen(hist_of(S["copilot"], "content"), system=sysmsg, json_out=True))
            if out.get("rfx"): S["rfx"] = out["rfx"]; S["rfx"].setdefault("gate_questions", [0, 2])
            S["copilot"].append({"role": "assistant", "content": out.get("reply") or "Updated the RFx."}); st.rerun()
    with right:
        st.subheader(S["rfx"].get("category", "RFx"))
        st.dataframe(pd.DataFrame(S["rfx"]["lines"]), height=330, hide_index=True)
        st.write("**Questionnaire**"); [st.write(f"{i}. {q}" + (" ✅ gate" if i in S["rfx"]["gate_questions"] else "")) for i, q in enumerate(S["rfx"]["questionnaire"])]
        if st.button("Send to vendors (simulated SMTP)"):
            S["sent"] = True
        if S["sent"]: st.success(f"Queued to 5 vendors via simulated SMTP. Replies arrive in the Vendor inbox.")

# ---------------- 2. Vendor inbox ----------------
elif page.startswith("2"):
    st.header("Vendor inbox: whatever they send, as they send it")
    ref = st.file_uploader("Optional reference: last year's PO rates (CSV) so 'same as last year' can be resolved", type=["csv"])
    if ref: S["ref"] = ref.getvalue().decode("utf-8", "ignore"); S["ref_name"] = ref.name
    files = st.file_uploader("Drop vendor responses (xlsx, pdf, docx, jpg/png, eml, txt)", accept_multiple_files=True)
    if files and st.button("Read all responses", type="primary"):
        S["errors"] = {}
        for f in files:
            data = f.getvalue()
            if "attachment" in f.name.lower(): continue  # supporting docs are listed, not priced
            if f.name.lower().endswith(".csv"): S["ref"] = data.decode("utf-8", "ignore"); S["ref_name"] = f.name; continue  # price lists are reference data
            h = hashlib.md5(data + S["ref"].encode() + json.dumps(S["rfx"]["lines"]).encode() + (core.EXTRACT_PROMPT_JSON + MODEL).encode()).hexdigest()
            cp = CACHE / f"{h}.json"
            if cp.exists(): S["recs"][f.name] = json.loads(cp.read_text()); continue
            with st.spinner(f"Reading {f.name} ..."):
                content = [{"type": "text", "text": core.EXTRACT_PROMPT_JSON + "\n\nRFx lines:\n" + json.dumps(S["rfx"]["lines"], ensure_ascii=False) +
                            "\n\nRFx questionnaire (use these 0-based indexes as q_index):\n" + "\n".join(f"{i}: {q}" for i, q in enumerate(S["rfx"]["questionnaire"])) +
                            (core.REF_RULE + f"\n\nReference price list for the vendor in file '{S.get('ref_name', 'unknown')}' (buyer's records, NOT a vendor quote):\n{S['ref']}" if S["ref"] else "") +
                            f"\n\nVendor file name: {f.name}"}] + core.file_blocks(f.name, data)
                try:
                    raw = gen([types.Content(role="user", parts=to_parts(content))], json_out=True)
                    rec = core.clean_record(core.jparse(raw))
                except Exception as e:
                    S["errors"][f.name] = f"{type(e).__name__}: {str(e)[:1500]}"; continue
                taken = {r["vendor_name"] for k, r in S["recs"].items() if k != f.name}
                if rec["vendor_name"] in taken: rec["vendor_name"] += f" ({f.name.split('_')[0]})"
                cp.write_text(json.dumps(rec)); S["recs"][f.name] = rec
        st.rerun()
    for n, m in S["errors"].items():  # kept in session state so they survive the page rerun
        st.error(f"Could not read {n}\n\n{m}")
    for name, rec in S["recs"].items():
        n_ok = sum(l["status"] in ("quoted", "inferred") for l in rec["lines"])
        with st.expander(f"{rec['vendor_name']}  ·  {name}  ·  {n_ok}/{len(S['rfx']['lines'])} lines priced"):
            for i in rec.get("issues", []): st.warning(i)
            st.json(rec["terms"])

# ---------------- 3. Comparison ----------------
elif page.startswith("3"):
    st.header("Side-by-side, same lines, same units, same currency")
    df, vend = frames()
    if df.empty: st.info("Read vendor responses first."); st.stop()
    st.dataframe(vend.drop(columns=["lines_quoted"]).style.format({c: "₹{:,.0f}" for c in vend.columns if c.endswith("_inr")}), hide_index=True)
    st.caption("Totals cover only the lines each vendor priced; suspected unit errors (⚠️) are held out until verified. Compare coverage before totals. Freight/rebate follow your sidebar assumptions.")
    piv = df.pivot(index="line_no", columns="vendor", values="unit_price_inr")
    def cell(r):
        if r.status == "unreadable": return "❓ unreadable"
        if r.status == "not_quoted" or pd.isna(r.unit_price_inr): return "— " + ("n/a" if not r.warns else "excluded")
        mark = "⚠️" if any("verify" in f for f in r.warns) else "≈" if r.status == "inferred" else "✓" if r.confidence == "high" else "?"
        return f"{mark} {r.unit_price_inr:,.2f}"
    disp = df.assign(c=df.apply(cell, axis=1)).pivot(index="line_no", columns="vendor", values="c")
    names = {l["no"]: l["name"] for l in S["rfx"]["lines"]}
    disp.insert(0, "line", [names.get(i, str(i)) for i in disp.index])
    st.dataframe(disp.style.apply(lambda col: ["background-color:#d7f0dc" if (col.name in piv and not pd.isna(piv[col.name].get(i)) and piv[col.name].get(i) == piv.loc[i].min()) else "" for i in col.index]
                                  if col.name != "line" else [""] * len(col), axis=0), height=620)
    st.caption("✓ high confidence · ? low confidence · ≈ inferred from reference data · ⚠️ outlier vs other vendors · ❓ unreadable · green = cheapest per line")
    st.subheader("Why does this cell say that?")
    c1, c2 = st.columns(2)
    v = c1.selectbox("Vendor", sorted(df.vendor.unique())); ln = c2.selectbox("Line", [l["no"] for l in S["rfx"]["lines"]])
    row = df[(df.vendor == v) & (df.line_no == ln)].iloc[0]
    st.write(f"**{row.description}**  — vendor wrote **{row.price_native} {row.currency} {row.basis}**  → normalized **₹{row.unit_price_inr if pd.notna(row.unit_price_inr) else 'none'} per {row.uom}**")
    st.info(f"Evidence: {row.evidence or 'none'}\n\nNote: {row.note or '-'}\n\nFlags: {', '.join(row.warns) or '-'}")
    todo = df[(df.vendor == v) & df.needs_review]
    if len(todo) and st.button(f"Draft clarification email to {v} ({len(todo)} cells)"):
        items = "\n".join(f"- Line {r.line_no} {r.description}: {r.note or ', '.join(r.warns) or r.status}" for r in todo.itertuples())
        m = gen(f"Draft a short, polite procurement email to {v} asking them to confirm these items in writing (unit basis, price, or missing lines):\n{items}")
        st.text_area("Draft", m, height=260)

# ---------------- 4. Analyst ----------------
else:
    st.header("Ask anything about the comparison")
    df, vend = frames()
    if df.empty: st.info("Read vendor responses first."); st.stop()
    d = df.drop(columns=["warns"]).assign(warns=df.warns.apply("; ".join))
    for m in S["analyst"]:
        with st.chat_message(m["role"]): st.write(m["text"])
    if S["last_result"] is not None and isinstance(S["last_result"], pd.DataFrame):
        buf = io.BytesIO(); S["last_result"].to_excel(buf, index=False)
        st.download_button("Export last table (xlsx)", buf.getvalue(), "analysis.xlsx")
    if S["last_fig"] is not None: st.pyplot(S["last_fig"])
    if q := st.chat_input("e.g. cheapest per line, only among vendors who cleared quality"):
        S["analyst"].append({"role": "user", "text": q}); S["last_result"] = S["last_fig"] = None
        sysmsg = f"""You are a procurement analyst for a buyer. Answer ONLY from the data via the run_python tool; never guess numbers.
Data in Python: `df` (one row per vendor x RFx line) and `vend` (one row per vendor). df columns: vendor, line_no, description, qty, uom, status(quoted|inferred|not_quoted|unreadable),
confidence, price_native, currency, basis, unit_price_inr (normalized, ex-GST), line_value_inr, evidence, note, warns, needs_review. vend columns: {list(vend.columns)}.
Buyer assumptions already applied: FX {fx} INR/USD, freight {freight_pct}% on freight-extra vendors, rebates {'applied' if apply_rebate else 'NOT applied'}. GST is excluded for everyone.
Vendor quality gate: `vend.quality_gate` is Cleared / Not cleared / Unverified. Treat Unverified as NOT cleared but say so.
Rules: always state coverage (a vendor missing lines is not comparable on totals); say which cells are inferred/low-confidence/flagged and how much money rides on them;
when a scenario drops vendors or lines, recompute rather than eyeball; end award suggestions with the assumptions and the 2-3 things to verify before committing.
Assign tables to `result` and optional matplotlib figures to `fig`. Be concise; the buyer is senior."""
        ctx = dict(df=d, vend=vend)
        def run_python(code: str) -> str:
            """Run pandas code over df and vend. Assign a result table to `result` and an optional matplotlib figure to `fig`. Returns printed output."""
            out, res, fig = core.run_python(code, ctx)
            if isinstance(res, pd.DataFrame): S["last_result"] = res
            if fig is not None: S["last_fig"] = fig
            return out
        ans = gen(hist_of(S["analyst"], "text"), system=sysmsg, tools=[run_python])
        S["analyst"].append({"role": "assistant", "text": ans or "(no answer)"}); st.rerun()
