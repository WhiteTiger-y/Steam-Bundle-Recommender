# app/

The web app for the demo (Track C, Streamlit by default). It reads exported
Parquet tables only and never runs Spark.

Planned files:

| File | What it does |
|---|---|
| `export.py` | writes the app's tables from one frozen run into `data/app/` |
| `streamlit_app.py` | entry point: player lookup |
| `pages/` | backlog profile, recommendations, bundles, model comparison |

Data contract: the columns of every exported table are listed in `export.py`.
Schema changes are announced in the daily sync.
