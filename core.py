"""Pure logic (no Streamlit): extraction schema, deterministic normalization, validation, analyst sandbox.
Design rule: the LLM reads documents; code does the arithmetic."""
import base64, io, contextlib
import numpy as np
import pandas as pd

DIV = {"per_piece": 1, "per_set": 1, "per_kg": 1, "per_100": 100, "per_1000": 1000}
PIECE_BASES = {"per_piece", "per_set", "per_100", "per_1000"}

EXTRACT_TOOL = {
    "name": "record_quote",
    "description": "Record everything a vendor response says, mapped to the RFx line numbers.",
    "input_schema": {"type": "object", "required": ["vendor_name", "lines", "terms", "questionnaire", "issues"], "properties": {
        "vendor_name": {"type": "string"},
        "lines": {"type": "array", "items": {"type": "object", "required": ["line_no", "status", "confidence", "evidence"], "properties": {
            "line_no": {"type": "integer"},
            "status": {"type": "string", "enum": ["quoted", "inferred", "not_quoted", "unreadable"]},
            "price": {"type": ["number", "null"], "description": "Number exactly as written by the vendor, before any conversion"},
            "currency": {"type": "string"},
            "basis": {"type": "string", "enum": ["per_piece", "per_100", "per_1000", "per_kg", "per_set", "unknown"]},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            "evidence": {"type": "string", "description": "Where this came from: cell ref / page / short verbatim snippet"},
            "note": {"type": "string"}}}},
        "terms": {"type": "object", "properties": {
            "freight": {"type": "string", "enum": ["included", "extra", "unknown"]},
            "gst": {"type": "string", "enum": ["included", "extra", "unknown"]},
            "payment_days": {"type": ["integer", "null"]}, "validity_days": {"type": ["integer", "null"]},
            "fx_rate_stated": {"type": ["number", "null"]},
            "rebate_pct": {"type": ["number", "null"]}, "rebate_threshold_inr": {"type": ["number", "null"]},
            "rebate_text": {"type": "string"}}},
        "questionnaire": {"type": "array", "items": {"type": "object", "required": ["q_index", "answer", "normalized"], "properties": {
            "q_index": {"type": "integer", "description": "0-based index into the RFx questionnaire"},
            "answer": {"type": "string"}, "normalized": {"type": "string", "enum": ["yes", "no", "unclear", "not_answered"]}}}},
        "issues": {"type": "array", "items": {"type": "string"}, "description": "Anything ambiguous, missing or contradictory the buyer should know"}}}}

EXTRACT_PROMPT = """You extract a vendor's quote for a buyer who may commit crores of rupees on it. Accuracy and honesty beat completeness.
Map every vendor item to the RFx line_no below (vendors use their own wording, e.g. '3P' = 3-ply). Rules:
- Record price EXACTLY as written, with the unit basis the vendor used (per piece, per 100, per kg...). Never convert yourself.
- Never invent. If a line is absent -> status not_quoted. If it is illegible/obscured -> unreadable with price null.
- If a price can only be derived from another document (e.g. 'rest same as last year' + a reference price list) -> status inferred, confidence medium, cite the reference row in evidence.
- Quantity discounts/rebates, freight, GST, FX, payment terms often hide in footnotes or prose: capture them in terms and mention the text.
- Answer questionnaire items only from what the vendor actually said; otherwise not_answered. 'In progress' is not 'yes'.
- Use confidence low when you are guessing at the unit basis, a smudged digit, or a vague description match. Add anything doubtful to issues.
Always finish by calling record_quote."""

RFX_TOOL = {"name": "set_rfx", "description": "Replace the current RFx draft with the full updated version.",
            "input_schema": {"type": "object", "required": ["category", "lines", "questionnaire", "terms"], "properties": {
                "category": {"type": "string"},
                "lines": {"type": "array", "items": {"type": "object", "required": ["no", "name", "qty", "uom"], "properties": {
                    "no": {"type": "integer"}, "name": {"type": "string"}, "qty": {"type": "number"}, "uom": {"type": "string"}}}},
                "questionnaire": {"type": "array", "items": {"type": "string"}},
                "gate_questions": {"type": "array", "items": {"type": "integer"}, "description": "0-based indexes of questions that must be 'yes' to clear quality"},
                "terms": {"type": "object"}}}}


def file_blocks(name, data):
    """Turn an uploaded vendor file into model-readable content blocks."""
    ext = name.lower().rsplit(".", 1)[-1]
    b64 = lambda: base64.standard_b64encode(data).decode()
    if ext == "pdf":
        return [{"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": b64()}}]
    if ext in ("jpg", "jpeg", "png", "webp"):
        mt = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}[ext]
        return [{"type": "image", "source": {"type": "base64", "media_type": mt, "data": b64()}}]
    if ext in ("xlsx", "xlsm"):
        import openpyxl
        wb, out = openpyxl.load_workbook(io.BytesIO(data), data_only=True), []
        for ws in wb:
            out.append(f"## Sheet: {ws.title}")
            for row in ws.iter_rows():
                cells = [f"{c.coordinate}={c.value}" for c in row if c.value not in (None, "")]
                if cells: out.append(" | ".join(cells))
        return [{"type": "text", "text": "\n".join(out)}]
    if ext == "docx":
        import docx
        d, out = docx.Document(io.BytesIO(data)), []
        out += [p.text for p in d.paragraphs if p.text.strip()]
        for t in d.tables:
            out += [" | ".join(c.text for c in r.cells) for r in t.rows]
        return [{"type": "text", "text": "\n".join(out)}]
    return [{"type": "text", "text": data.decode("utf-8", "ignore")}]


import re
_DIM = re.compile(r"\d{2,4}\s*[x×]\s*\d{2,4}(?:\s*[x×]\s*\d{2,4})?", re.I)
def _dims(s): return {re.sub(r"\s", "", m.group(0).lower().replace("×", "x")) for m in _DIM.finditer(s or "")}


def norm_cur(s):
    s = str(s or "INR").upper()
    if "USD" in s or "$" in s or "DOLLAR" in s: return "USD"
    if any(k in s for k in ("INR", "RS", "₹", "RUPEE")): return "INR"
    return s.strip() or "INR"


def build_frames(rfx, recs, fx, freight_pct=0.0, apply_rebate=False):
    """recs: {file_key: extraction}. Returns (long_df, vendor_df). Deterministic; every flag is explained."""
    gate = rfx.get("gate_questions", [])
    rows = []
    for rec in recs.values():
        q = {l["line_no"]: l for l in rec.get("lines", [])}
        for ln in rfx["lines"]:
            x = q.get(ln["no"], {"status": "not_quoted", "confidence": "high", "evidence": "", "note": ""})
            warns, unit = [], None
            price, basis, cur = x.get("price"), x.get("basis", "unknown"), norm_cur(x.get("currency"))
            if x["status"] in ("quoted", "inferred") and price is not None:
                if basis not in DIV: warns.append("unit basis unknown")
                elif ln["uom"] == "kg" and basis != "per_kg": warns.append(f"RFx unit is kg but vendor basis is {basis}")
                elif ln["uom"] != "kg" and basis not in PIECE_BASES: warns.append(f"RFx unit is {ln['uom']} but vendor basis is {basis}")
                elif cur not in ("INR", "USD"): warns.append(f"unsupported currency {cur}")
                else:
                    unit = price / DIV[basis] * (fx if cur == "USD" else 1)
                    if cur == "USD": warns.append("converted at buyer FX assumption")
            want, got = _dims(ln["name"]), _dims(x.get("evidence", ""))
            if unit is not None and want and got and not (want & got):  # evidence quotes a different item than the line it priced
                warns.append(f"evidence cites {sorted(got)[0]}, not {sorted(want)[0]} - verify item match")
            rows.append(dict(vendor=rec["vendor_name"], line_no=ln["no"], description=ln["name"], qty=ln["qty"], uom=ln["uom"],
                             status=x["status"], confidence=x.get("confidence", "low"), price_native=price, currency=cur, basis=basis,
                             unit_price_inr=unit, evidence=x.get("evidence", ""), note=x.get("note", ""), warns=warns))
    df = pd.DataFrame(rows)
    if df.empty: return df, pd.DataFrame()
    med = df.groupby("line_no")["unit_price_inr"].agg(["median", "count"])
    for i, r in df.iterrows():  # cross-vendor sanity check catches per-100 / per-kg slips
        if r.unit_price_inr is not None and not pd.isna(r.unit_price_inr) and med.loc[r.line_no, "count"] >= 3:
            ratio = r.unit_price_inr / med.loc[r.line_no, "median"]
            if ratio < 0.6 or ratio > 1.6: df.at[i, "warns"] = r.warns + [f"{ratio:.2f}x the median of vendors - verify unit/basis"]
    df["line_value_inr"] = df.unit_price_inr * df.qty
    df["held_out"] = df.warns.apply(lambda w: any("verify" in f for f in w))  # suspected unit errors never enter totals
    df.loc[df.held_out, "line_value_inr"] = np.nan
    df["needs_review"] = df.apply(lambda r: r.confidence == "low" or r.status in ("unreadable", "inferred") or
                                  any("verify" in f or "basis" in f for f in r.warns), axis=1)
    vend = []
    for rec in recs.values():
        d, t = df[df.vendor == rec["vendor_name"]], rec.get("terms", {})
        goods = d.line_value_inr.sum(skipna=True); n = int(d.line_value_inr.notna().sum()); held = int(d.held_out.sum())
        reb = 0.0
        if apply_rebate and t.get("rebate_pct") and goods >= (t.get("rebate_threshold_inr") or 0): reb = goods * t["rebate_pct"] / 100
        fr = goods * freight_pct / 100 if t.get("freight") != "included" else 0.0
        ans = {a["q_index"]: a["normalized"] for a in rec.get("questionnaire", [])}
        g = [ans.get(i, "not_answered") for i in gate]
        gstat = "Cleared" if g and all(v == "yes" for v in g) else "Not cleared" if "no" in g else "Unverified"
        vend.append(dict(vendor=rec["vendor_name"], lines_quoted=n, held_out_for_verification=held, coverage=f"{n}/{len(rfx['lines'])}", goods_total_inr=goods,
                         rebate_inr=reb, freight_assumed_inr=fr, landed_total_inr=goods - reb + fr, quality_gate=gstat,
                         freight=t.get("freight", "unknown"), gst=t.get("gst", "unknown"), payment_days=t.get("payment_days"),
                         rebate_text=t.get("rebate_text", ""), cells_needing_review=int(d.needs_review.sum()), issues="; ".join(rec.get("issues", []))))
    return df, pd.DataFrame(vend)


def run_python(code, ctx):
    """Demo-grade sandbox for the analyst agent: runs model-written pandas on the extracted data."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, builtins, math, re, json, datetime, statistics, collections
    ok = {"pandas", "numpy", "matplotlib", "matplotlib.pyplot", "math", "re", "json", "datetime", "statistics", "collections", "itertools"}
    def _imp(name, *a, **k):
        if name.split(".")[0] not in {m.split(".")[0] for m in ok}: raise ImportError(f"import of {name} is not allowed")
        return builtins.__import__(name, *a, **k)
    names = ("len range min max sum round sorted list dict set tuple enumerate zip abs str float int bool print any all map filter reversed "
             "isinstance type repr format pow divmod next iter slice frozenset getattr hasattr Exception ValueError KeyError TypeError").split()
    safe = {k: getattr(builtins, k) for k in names}; safe["__import__"] = _imp
    env = dict(ctx, __builtins__=safe, pd=pd, np=np, plt=plt, math=math, result=None, fig=None)  # ONE namespace so lambdas see variables
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf): exec(code, env)
        out = (buf.getvalue() or "")[:4000]
        res = env.get("result")
        if isinstance(res, pd.DataFrame): out += "\nresult (first 40 rows):\n" + res.head(40).to_string()
        elif res is not None: out += "\nresult: " + str(res)[:3000]
        return out or "(no output - assign to `result` or print)", res, env.get("fig")
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}", None, None


EXTRACT_SHAPE = """Return ONLY one JSON object (no markdown) with exactly this shape, including an entry in "lines" for EVERY RFx line_no (use not_quoted when absent):
{"vendor_name": "...", "lines": [{"line_no": 1, "status": "quoted|inferred|not_quoted|unreadable", "price": 12.5, "currency": "INR|USD", "basis": "per_piece|per_100|per_1000|per_kg|per_set|unknown", "confidence": "high|medium|low", "evidence": "cell ref / page / short snippet", "note": ""}],
"terms": {"freight": "included|extra|unknown", "gst": "included|extra|unknown", "payment_days": null, "validity_days": null, "fx_rate_stated": null, "rebate_pct": null, "rebate_threshold_inr": null, "rebate_text": ""},
"questionnaire": [{"q_index": 0, "answer": "...", "normalized": "yes|no|unclear|not_answered"}], "issues": ["..."]}
price is null when not quoted or unreadable."""
REF_RULE = ("\n\nIMPORTANT about the reference price list: it holds ONE vendor's earlier PO rates (named below). Use it ONLY if THIS vendor's own response explicitly says to reuse "
            "earlier/last-year rates AND the response is from that vendor. NEVER use it to fill gaps, unreadable cells or missing lines for any other vendor.")
EXTRACT_PROMPT_JSON = EXTRACT_PROMPT.replace("Always finish by calling record_quote.", EXTRACT_SHAPE)
TABLE_RULES = """

Rules for photos and scans of tables or rate cards:
- The page may be tilted, so a price can sit visibly higher or lower than its label. Match every price to its row by following the ruled line or shaded band, or by the printed row number. NEVER match by horizontal pixel height.
- If rows have printed numbers, every number from first to last has a price (or an obscured mark). Do not report the last row as missing unless it is truly absent, and report an obscured price on the exact row where the mark sits.
- Before answering, count the rows and the prices; if the counts differ, say so in issues.
- For these tables, copy the printed row number and label next to the price into evidence (e.g. "row 12 '600x450x400 5P' -> price obscured").
General rule: evidence MUST begin with the vendor's own label for THAT exact item, in quotes, plus where it is, e.g. "'550x450x350 5P' @ row 17" or "'RSC 300x200x150' @ cell A6". Mark a line quoted only if you can point to the vendor's own words or cell for that exact item. If you are unsure which item a price belongs to, use not_quoted or low confidence, never a guess."""
EXTRACT_PROMPT_JSON += TABLE_RULES


def jparse(text):
    import json, re
    t = re.sub(r"^```(?:json)?|```$", "", (text or "").strip(), flags=re.M).strip()
    return json.loads(t)


def clean_record(rec):
    """Model output is untrusted: fill defaults, drop malformed lines, never crash the grid."""
    rec = rec if isinstance(rec, dict) else {}
    lines = []
    for l in rec.get("lines") or []:
        try: ln = int(l["line_no"])
        except Exception: continue
        st = l.get("status") if l.get("status") in ("quoted", "inferred", "not_quoted", "unreadable") else "unreadable"
        p = l.get("price")
        try: p = float(p) if p is not None else None
        except Exception: p, st = None, "unreadable"
        lines.append(dict(line_no=ln, status=st, price=p, currency=str(l.get("currency") or "INR"), basis=l.get("basis") or "unknown",
                          confidence=l.get("confidence") if l.get("confidence") in ("high", "medium", "low") else "low",
                          evidence=str(l.get("evidence") or ""), note=str(l.get("note") or "")))
    return dict(vendor_name=str(rec.get("vendor_name") or "Unknown vendor"), lines=lines, terms=rec.get("terms") or {},
                questionnaire=_clean_q(rec.get("questionnaire")), issues=[str(i) for i in rec.get("issues") or []])


def _clean_q(qs):
    out = []
    for q in qs or []:
        try: out.append(dict(q_index=int(q["q_index"]), answer=str(q.get("answer") or ""),
                             normalized=q.get("normalized") if q.get("normalized") in ("yes", "no", "unclear", "not_answered") else "unclear"))
        except Exception: continue
    return out
