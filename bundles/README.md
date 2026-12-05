# bundles/

Turns each player's top recommendations into bundles of 3-5 games.

Planned files:

| File | What it does |
|---|---|
| `bundling.py` | shared code: co-ownership rules, bundle assembly, ranking, budget check |
| `01_co_ownership.py` / `.ipynb` | FP-Growth on played games (canonical IDs, co-owned sets excluded), rules ranked by lift |
| `02_bundles.py` / `.ipynb` | candidates from the blend, 3-5 games, genre diversity, price within budget (`can_bundle` games only) |

Reads: `<run>/models/`, `<run>/features/`, `<run>/games/`.
Writes: `<run>/bundles/` for `app/`.
