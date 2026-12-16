# steam_2026/

For the catalog-backed Streamlit extension, see the [2016 and 2026 training comparison](../docs/presentation/model_training_2016_vs_2026.md).
It includes reproduction commands and the launch settings. The original `als_2026.py`
experiment is separate from the new serving package.

A second, separate data set: **the same players' Steam libraries today**.

The project's main data set is the 2016 UCSD snapshot. Every player in it has a
`steam_id`, so `fetch_steam_libraries.py` can ask the official Steam Web API
(`IPlayerService/GetOwnedGames`) for each of those players' current library.
The result sits in `data/steam_2026/` (ignored by Git), in the same format as
the 2016 `australian_users_items` file. The two sets are never mixed: the 2016
pipeline, its split and its results are unchanged.

## Run it

1. Get a free key at <https://steamcommunity.com/dev/apikey> (you need a Steam account).
2. Set it for this terminal only, so it never lands in a file:
   ```powershell
   $env:STEAM_API_KEY = "<your key>"
   ```
3. Try 20 players first, then run the rest:
   ```powershell
   python steam_2026/fetch_steam_libraries.py fetch --limit 20
   python steam_2026/fetch_steam_libraries.py status
   python steam_2026/fetch_steam_libraries.py fetch
   ```
   About 88,000 players at one call per second takes about a day. Each run stops
   at 95,000 calls (under Steam's 100,000 a day). Stopping and restarting is safe:
   it continues where it left off.
4. Write the 2016-format file:
   ```powershell
   python steam_2026/fetch_steam_libraries.py build
   ```
   This creates `data/steam_2026/raw/australian_users_items.json.gz`.

## Collect as a team

Each person uses **their own key on their own computer** and fetches a
**different slice** of the players, so nobody fetches the same player twice.
With 3 people the job takes about 8 hours instead of 24.

1. Everyone: `git pull`, have the 2016 raw files and `config/local.json` set up.
2. Person 1 runs `fetch --shard 1/3`, person 2 `fetch --shard 2/3`, person 3 `fetch --shard 3/3`.
3. Each person renames their `data/steam_2026/libraries.jsonl` to `libraries_<name>.jsonl`
   and puts it in the team's shared Drive folder (it holds Steam IDs and usernames:
   keep it in the team folder, never in Git or anywhere public).
4. One person downloads the files and combines them, then builds:
   ```powershell
   python steam_2026/fetch_steam_libraries.py merge libraries_alex.jsonl libraries_sam.jsonl
   python steam_2026/fetch_steam_libraries.py build
   ```
   Merging is safe to repeat; the newest record per player wins.

Never share or reuse someone else's key: one key per person.

## Train ALS on the 2026 set (knows recent games)

```powershell
python steam_2026/als_2026.py
python models/recommend_steam_id.py <your steam id> --data-set 2026
```

`als_2026.py` tests ALS against popularity on the 2026 libraries (one hidden
played game per player with 5+ played games), then retrains on everything and
saves `data/steam_2026/models/als/` and `data/steam_2026/games.parquet`. Ratings
are log(1 + hours): the 2026 set has no reviews. There are no prices for recent
games yet, so bundle ideas from the 2026 model show names and popularity only.

## What to know

- **Public profiles only.** Private and friends-only profiles return nothing and
  are recorded as `private`. Expect a large share of them.
- **Only libraries and playtime** come back: no reviews and no store data. The
  2026 file uses the same `user_id` as 2016, so players can be compared across
  the two sets.
- **The cleaning pipeline is set up for 2016** (snapshot date, release window,
  prices from the 2017-18 store file). Running it on the 2026 set needs those
  settings changed and newer store data; that is a Track A decision.
- Follow the [Steam Web API Terms of Use](https://steamcommunity.com/dev/apiterms).
  The collected data stays on your computer and out of Git.
- Tests: `tests/test_fetch_steam.py` (against a fake Steam API).
