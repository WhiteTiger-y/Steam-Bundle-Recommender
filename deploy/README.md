# The app on Streamlit Community Cloud

These two folders let the app run on https://share.streamlit.io with real data:

| Folder | What | Made with |
|---|---|---|
| `app_export/` | The app tables of the frozen run `20261205T005712Z_d4e4107d` (1,000 sample players) | `python -m app.export <run> --out deploy/app_export`, with a private `STEAM_APP_USER_ID_SALT` |
| `app_live_2026/` | The 2026 model for live Steam accounts: game data only, no players | a copy of `data/app_live_2026` |

Player IDs here are scrambled with a private secret that is not in this repository, so nobody can look a
player up by their Steam name. The contents are otherwise the same as the team's `app_export_insights`.

## Deploy

1. Go to https://share.streamlit.io and sign in with the GitHub account that owns the repository.
2. **Create app**, then fill in:

   | Field | Value |
   |---|---|
   | Repository | `WhiteTiger-y/Steam-Bundle-Recommender` |
   | Branch | `feature/steam-2026-live` |
   | Main file path | `app/Home.py` |

3. Open **Advanced settings**:
   - **Python version:** 3.11
   - **Secrets:** paste the four lines from your own `.streamlit/secrets.toml` (it is not in Git), with your
     Steam key in place of `PASTE-YOUR-NEW-STEAM-KEY-HERE`:

     ```toml
     STEAM_APP_DATA_DIR = "deploy/app_export"
     STEAM_APP_LIVE_DIR = "deploy/app_live_2026"
     STEAM_APP_USER_ID_SALT = "<the secret from your secrets.toml>"
     STEAM_API_KEY = "<your Steam key>"
     ```

4. **Deploy.** The first start installs everything and takes 5 to 10 minutes.

Check it: **About** passes the data check, **Insights** has three filled tabs, and **Library > Use a Steam account**
says "Live model · 2026".

## Change it later

- **Secrets** (a new key, for example): your app's menu > **Settings** > **Secrets**. The app restarts by itself.
- **Code:** push to `feature/steam-2026-live`; the app updates within a minute.
- **New data:** export again with the same `STEAM_APP_USER_ID_SALT` into `deploy/app_export`, then commit and push.
  The salt has to match the one in the Secrets, or live accounts and exported players use different ID schemes.

The app's link is public, and live lookups use the key in the Secrets. Steam allows 100,000 lookups a day per key.
If the key leaks, revoke it at https://steamcommunity.com/dev/apikey and paste a new one into the Secrets.
