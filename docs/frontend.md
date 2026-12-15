# Steam Bundle Recommender Frontend

The [Streamlit app](../app/Home.py) lets you explore a player's library, see recommended games and bundles, and compare models. The standard demo reads Parquet files and runs without Spark, Java, or a Steam API key.

## Start the app

Use Python 3.11 and run all commands from the repository root. Create the virtual environment once. If you already have one, skip the first command.

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**On either platform**, install the frontend dependencies once, then start the app.

```sh
python -m pip install "numpy>=1.26" "pandas>=2.1,<4" "pyarrow>=15,<25" "streamlit>=1.60,<2"
python -m streamlit run app/Home.py
```

Open [localhost:8501](http://localhost:8501) or use the local URL printed in the terminal. Press **Ctrl+C** to stop the server. On later visits, activate the environment and repeat only the launch command.

## Use the real demo data

By default, the app loads fictional players and games from `app/mock_data/`. For the presentation, extract the team's `app_export.zip` so that all nine Parquet files sit directly inside `data/app_export/`. If the folder is already populated, skip extraction.

Stop the server and check the export with `python -m app.contract data/app_export`. Once all checks pass, restart with the command for your platform.

**macOS or Linux**

```bash
STEAM_APP_DATA_DIR=data/app_export python -m streamlit run app/Home.py
```

**Windows PowerShell**

```powershell
$env:STEAM_APP_DATA_DIR = "data/app_export"
python -m streamlit run app/Home.py
```

Open **About → Data check** to confirm the folder and run ID. Game covers load from Steam over the internet. If images are unavailable, the cards still show game titles.

## Explore the demo

| Page | What to try |
| --- | --- |
| Store → Featured | Switch between Experienced, Casual, and New Player examples to see how play history affects recommendations. |
| Library | Choose a player by tier or ID. Review playtime, unplayed games, and genre preferences. |
| Store → Bundle Recommendations | Compare bundle prices, estimated budgets, and co-play explanations. The historical price slider filters existing bundles. For a 2026 live account, the sidebar rebuilds bundles from the session library. |
| Store → Recommended Games | Switch models and compare the top 20 games. Discovery picks are games outside the most-played group. |
| Comparison | Switch between the historical experiment, 2026 model results and the [2026 bundle benchmark](steam_2026/bundle_benchmark_2026.md). Compare default bundles with a $15–$25 price limit. |
| Insights | Browse player groups, games often played together, and how long each pipeline stage took. A tab without data says which stage produces it. |
| About | Check the data source, historical pricing assumptions, and table validation results. |

## Optional Steam account lookup

With real data, **Library → Use a Steam account** can load a public library by Steam ID, profile name, or profile link. This feature requires the full project dependencies, model files from the same run, and a private `STEAM_API_KEY`. Follow the [account setup instructions](../README.md#try-it-with-a-steam-account) before launching.

## Frontend files

- [Home.py](../app/Home.py) defines navigation and loads the shared theme.
- [pages/](../app/pages/) contains the seven page layouts.
- [ui.py](../app/ui.py), [components.py](../app/components.py), and [charts.py](../app/charts.py) define cards, shared controls, and charts.
- [settings.py](../app/settings.py) selects the data folder. [data.py](../app/data.py) loads tables and keeps the selected player across pages.
- The [data contract](data_contract.md) describes the nine required tables, the optional ones, and how to create a new export.


## Customize 2026 live bundles

Load a Steam account in Library and open Store → Bundle Recommendations. Featured and Bundle Recommendations default to Blend for players with recognized play history. Blend combines ALS + discovery with popularity using the same history-dependent weights as individual recommendations. Switch to Popular or ALS + discovery to compare. Without recognized play history, only Popular is available for bundles.

The default view offers three bundles in each of Best Match, Explore, and Budget. Popular Picks replaces Best Match for the popularity model. Budget favors more games at a given price.

Prices are per bundle in USD after the simulated discount. Cheap is below $15, Medium is $15 through $34.99, and High starts at $35.

All sidebar questions are optional. Choose three to six bundles per category, set either budget limit, or favor genres and tags. Exclusions apply to individual recommendations too. Type a title prefix such as `Battlefield` to skip that series. Interests affect ranking, while exclusions and price limits are strict.

Use **Apply preferences** to rebuild without another Steam request. If only one tier fits, the app looks for more bundles in that tier. It may show fewer when candidates run out. **Reset preferences** restores defaults.
