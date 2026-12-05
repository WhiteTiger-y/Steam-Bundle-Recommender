# extra_data/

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
   python extra_data/fetch_steam_libraries.py fetch --limit 20
   python extra_data/fetch_steam_libraries.py status
   python extra_data/fetch_steam_libraries.py fetch
   ```
   About 88,000 players at one call per second takes about a day. Each run stops
   at 95,000 calls (under Steam's 100,000 a day). Stopping and restarting is safe:
   it continues where it left off.
4. Write the 2016-format file:
   ```powershell
   python extra_data/fetch_steam_libraries.py build
   ```
   This creates `data/steam_2026/raw/australian_users_items.json.gz`.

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
