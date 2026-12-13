# The scroll presentation

The talk as a game level: scroll, and a student with a torch commutes on the R line, from Washington Square
down at 8 St-NYU, under the East River, and up at Jay St-MetroTech to NYU Tandon. The results, the live
"Wanna try?" lookup and the credits are stops on the way.

## Run it

You need Python 3.11 (3.10 or newer should work) and a browser. Run everything from the repository root.

1. **Get the code**

   ```sh
   git fetch
   git switch feature/steam-2026-live
   git pull
   ```

2. **Install, once**

   ```powershell
   # Windows, with conda
   conda create -n steam python=3.11 -y
   conda activate steam
   pip install -r requirements.txt
   ```

   ```sh
   # Mac or Linux
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Add the data from the team Drive** (never from GitHub), for live accounts and the real app tables:

   | Folder | Used for |
   |---|---|
   | `data/app_live_2026/` | "Wanna try?" and live accounts in the app |
   | `data/app_export_insights/` | the app's players, bundles and Insights page |

   Without them the presentation still runs, with a made-up test player, and the app shows mock data.

4. **Start it**

   ```sh
   python docs/presentation/web/serve.py
   ```

   Paste your own [Steam key](https://steamcommunity.com/dev/apikey) when it asks and press Enter. Nothing shows
   while you paste. Press Enter alone to skip it. The browser opens http://localhost:8600.

5. **Stop it** with Ctrl+C in the terminal. That stops the app too.

Never put your key in a file, a screenshot or a chat. If it was seen, revoke it on the same Steam page and make a new one.

## Present with it

- **Move:** scroll, or use the arrow keys, Space or a clicker to go from one resting point to the next. The
  squares at the top jump to a scene. Press F11 for full screen.
- **Wanna try?** uses the 2026 model in `data/app_live_2026` (or `STEAM_APP_LIVE_DIR`) and the app's own code,
  so it gives the same bundles as the app. Links and libraries are not logged or saved.
- **No internet or key:** everything else still works, and "Use our test player" shows a made-up library.
  Game pictures come from Steam; without internet, cards show the game's taste sprite instead.
- **Open the full app** on the last scene works by itself: `serve.py` also starts the app at http://localhost:8501
  with the newest export and the 2026 model, and stops it again with Ctrl+C. If the app already runs there, it is
  left alone. `--no-app` skips it.

## If something is wrong

| You see | Do this |
|---|---|
| "No Steam key" | Start it again and paste the key when it asks |
| "The 2026 model is not on this computer" | Step 3: add `data/app_live_2026/` |
| "This profile hides its game details" | In Steam: Edit Profile > Privacy Settings > Game details > Public |
| The app shows the 2016 model or old tables | The terminal has old settings: open a new one and start again |
| "Address already in use", or WinError 10048 | It already runs: open http://localhost:8600, or add `--port 8610` |

## Change it

`data.js` holds every number on the page. It is written by `python docs/presentation/web/build_data.py` from
the frozen run and the 2026 results table; do not edit it by hand. Headline words such as "14 times" are in
`index.html` and `show.js`.

Fonts: [Jersey 25](https://fonts.google.com/specimen/Jersey+25) and [Figtree](https://fonts.google.com/specimen/Figtree),
both under the Open Font License (`fonts/OFL-*.txt`).
