# Huddle: live cricket companion (prototype)

- `pipeline/build.py` reads Cricsheet IPL ball-by-ball JSON and writes `site/matches.json`:
  - win probability per ball (two logistic models, batting first and chasing, trained only on matches before each showcase match)
  - leverage (how much the next ball can swing the game) and a drama score that drives the "tune in now" alerts
  - a stats pack for each match: head-to-heads, venue, death overs, chasing, season, vs opponent, IPL records, chase-from-this-position history
- `site/index.html` replays the match as if live: fact cards for the room, phone alerts, 20-second catch-up, quick answers. It's a static site: no server code and no API keys.

Run locally: `cd site` then `python -m http.server 8000 --bind 127.0.0.1`, and open http://127.0.0.1:8000

Rebuild the data:

    curl -L -o ipl_json.zip https://cricsheet.org/downloads/ipl_json.zip
    python pipeline/build.py ipl_json.zip site/matches.json

You need Python 3 with numpy and scikit-learn. To add a match, put its Cricsheet file id in `SHOWCASE` and its players in `NAMES`.
