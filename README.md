# InsightStream

AI-native business intelligence: turn large datasets into **persona-driven dashboards** with Polars, Streamlit, and an LLM.

## Features

- **Large files**: Polars lazy evaluation (`pl.scan_csv` / `pl.scan_parquet`) for CSVs/Parquet up to ~1GB.
- **Smart Summary**: Only schema metadata (column names, types, 3 sample rows, null counts) is sent to the LLM—never the full dataset.
- **Context Portal**: Configure *who* is viewing (role) and *what* they need (goal); the AI returns a dashboard spec (metric cards, charts, suggested questions).
- **Dashboard**: Big-number cards, Plotly charts (bar/line/scatter/pie) from **pre-aggregated** data to avoid browser lag, plus an AI narrative and suggested questions.
- **Session cache**: Processed dataframe and spec are stored in `st.session_state` so toggles don’t re-run the pipeline.
- **Dirty data**: Nulls are handled (filled or dropped) in aggregation/visualization so charts don’t crash.
- **Privacy**: All processing is local; only the Smart Summary is sent to the LLM.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

Optional (for AI-generated dashboard design):

```bash
export OPENAI_API_KEY=sk-...
export OPENAI_MODEL=gpt-4o-mini   # optional, default is gpt-4o-mini
```

## Run

```bash
streamlit run app.py
```

## Project layout

| File          | Purpose |
|---------------|--------|
| `app.py`      | Streamlit UI: landing (drag-and-drop), Context Portal, dashboard (metrics, Plotly grid, AI narrative). |
| `processor.py`| Polars: lazy load, Smart Summary, aggregation for charts, metric computation. |
| `ai_engine.py`| Intelligence Hub: Smart Summary + Persona → LLM → strict JSON spec. |

Without `OPENAI_API_KEY`, the app still runs and uses a minimal default dashboard spec derived from column names.
