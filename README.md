# Kill the Quote Spreadsheet (prototype)
Run locally: `pip install -r requirements.txt && export GEMINI_API_KEY=... && streamlit run app.py`
Deploy: push to GitHub, create an app on share.streamlit.io, set `GEMINI_API_KEY` under Advanced settings > Secrets.
Demo files are in `sample_data/` (upload V1-V5 plus the FY25 CSV as the reference list; skip the `_attachment_` file, it is listed not priced).
Model: `gemini-2.5-flash` by default (override with GEMINI_MODEL).
