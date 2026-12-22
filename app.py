import math
import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Sports Prediction Agent",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

NBA_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
SOCCER_BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"

FOOTBALL_LEAGUES = {
    "English Premier League": "eng.1",
    "Spanish La Liga": "esp.1",
    "German Bundesliga": "ger.1",
    "Italian Serie A": "ita.1",
    "French Ligue 1": "fra.1",
    "UEFA Champions League": "uefa.champions",
}

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SportsPredictionResearchApp/1.0)"}


def api_get(url, params=None):
    response = requests.get(url, params=params, headers=HEADERS, timeout=25)
    response.raise_for_status()
    return response.json()


def scoreboard_url(sport, league_id=None):
    if sport == "NBA":
        return f"{NBA_BASE}/scoreboard"
    return f"{SOCCER_BASE}/{league_id}/scoreboard"


def parse_events(data, sport):
    rows = []
    for event in data.get("events", []):
        competitions = event.get("competitions", [])
        if not competitions:
            continue
        comp = competitions[0]
        competitors = comp.get("competitors", [])
        home = next((x for x in competitors if x.get("homeAway") == "home"), None)
        away = next((x for x in competitors if x.get("homeAway") == "away"), None)
        if not home or not away:
            continue

        status = comp.get("status", {}).get("type", {})
        completed = bool(status.get("completed", False))
        home_score = away_score = None
        try:
            if home.get("score") is not None and away.get("score") is not None:
                home_score = float(home["score"])
                away_score = float(away["score"])
        except (TypeError, ValueError):
            pass

        rows.append({
            "date": event.get("date", ""),
            "event_id": event.get("id", ""),
            "name": event.get("name", ""),
            "home": home.get("team", {}).get("displayName", "Home team"),
            "away": away.get("team", {}).get("displayName", "Away team"),
            "home_score": home_score,
            "away_score": away_score,
            "completed": completed and home_score is not None and away_score is not None,
            "status": status.get("detail", status.get("name", "Scheduled")),
            "sport": sport,
        })
    return rows


@st.cache_data(ttl=1800, show_spinner=False)
def get_upcoming(sport, league_id=None, days=7):
    url = scoreboard_url(sport, league_id)
    start = date.today()
    rows = []
    # Fetch each date separately for compatibility with ESPN scoreboard responses.
    for offset in range(days + 1):
        day = start + timedelta(days=offset)
        try:
            data = api_get(url, {"dates": day.strftime("%Y%m%d")})
            rows.extend(parse_events(data, sport))
        except Exception:
            continue
        time.sleep(0.08)
    unique = {r["event_id"]: r for r in rows if r["event_id"]}
    return sorted(unique.values(), key=lambda x: x["date"])


@st.cache_data(ttl=3600, show_spinner=False)
def get_recent_results(sport, league_id=None, days=35):
    url = scoreboard_url(sport, league_id)
    end = date.today()
    rows = []
    for offset in range(days, 0, -1):
        day = end - timedelta(days=offset)
        try:
            data = api_get(url, {"dates": day.strftime("%Y%m%d")})
            rows.extend([r for r in parse_events(data, sport) if r["completed"]])
        except Exception:
            continue
        time.sleep(0.08)
    unique = {r["event_id"]: r for r in rows if r["event_id"]}
    return sorted(unique.values(), key=lambda x: x["date"])


def team_history(results):
    history = {}
    for game in sorted(results, key=lambda x: x["date"]):
        for team, opponent, scored, conceded, home_away in [
            (game["home"], game["away"], game["home_score"], game["away_score"], "home"),
            (game["away"], game["home"], game["away_score"], game["home_score"], "away"),
        ]:
            history.setdefault(team, []).append({
                "date": game["date"],
                "opponent": opponent,
                "for": float(scored),
                "against": float(conceded),
                "venue": home_away,
                "result": "W" if scored > conceded else ("D" if scored == conceded else "L"),
            })
    return history


def recent_form(history, team, limit=5):
    games = history.get(team, [])
    return games[-limit:]


def poisson_probability(lam, goals):
    return math.exp(-lam) * (lam ** goals) / math.factorial(goals)


def football_probabilities(home_xg, away_xg):
    max_goals = 8
    home_dist = [poisson_probability(home_xg, i) for i in range(max_goals + 1)]
    away_dist = [poisson_probability(away_xg, i) for i in range(max_goals + 1)]
    home_win = draw = away_win = 0.0
    for h, ph in enumerate(home_dist):
        for a, pa in enumerate(away_dist):
            p = ph * pa
            if h > a:
                home_win += p
            elif h == a:
                draw += p
            else:
                away_win += p
    total = home_win + draw + away_win
    return [home_win / total, draw / total, away_win / total]


def nba_analysis(home, away, history):
    h = recent_form(history, home)
    a = recent_form(history, away)
    if len(h) < 3 or len(a) < 3:
        return {"ready": False, "reason": "At least 3 recent completed games per team are needed.",
                "home_n": len(h), "away_n": len(a)}

    h_for = sum(x["for"] for x in h) / len(h)
    h_against = sum(x["against"] for x in h) / len(h)
    a_for = sum(x["for"] for x in a) / len(a)
    a_against = sum(x["against"] for x in a) / len(a)

    # Transparent, provisional blend; not a trained or validated model.
    expected_home = (h_for + a_against) / 2 + 2.0
    expected_away = (a_for + h_against) / 2
    margin = expected_home - expected_away
    # Approximate normal CDF with a provisional 12-point game-margin SD.
    p_home = 0.5 * (1 + math.erf(margin / (12.0 * math.sqrt(2))))
    p_home = min(max(p_home, 0.01), 0.99)

    return {
        "ready": True, "home_n": len(h), "away_n": len(a),
        "home_for": h_for, "home_against": h_against,
        "away_for": a_for, "away_against": a_against,
        "expected_home": expected_home, "expected_away": expected_away,
        "p_home": p_home, "p_away": 1 - p_home,
        "home_form": h, "away_form": a,
    }


def football_analysis(home, away, history):
    h = recent_form(history, home)
    a = recent_form(history, away)
    if len(h) < 3 or len(a) < 3:
        return {"ready": False, "reason": "At least 3 recent completed games per team are needed.",
                "home_n": len(h), "away_n": len(a)}

    h_for = sum(x["for"] for x in h) / len(h)
    h_against = sum(x["against"] for x in h) / len(h)
    a_for = sum(x["for"] for x in a) / len(a)
    a_against = sum(x["against"] for x in a) / len(a)

    # Provisional recent-form Poisson estimate with a small home adjustment.
    home_xg = max(0.15, ((h_for + a_against) / 2) * 1.08)
    away_xg = max(0.15, (a_for + h_against) / 2)
    probs = football_probabilities(home_xg, away_xg)
    return {
        "ready": True, "home_n": len(h), "away_n": len(a),
        "home_for": h_for, "home_against": h_against,
        "away_for": a_for, "away_against": a_against,
        "home_xg": home_xg, "away_xg": away_xg,
        "p_home": probs[0], "p_draw": probs[1], "p_away": probs[2],
        "home_form": h, "away_form": a,
    }


def show_form(label, games):
    st.markdown(f"**{label} — recent results**")
    if not games:
        st.write("No recent results found.")
        return
    df = pd.DataFrame([{
        "Date": pd.to_datetime(x["date"]).strftime("%d %b"),
        "Opponent": x["opponent"],
        "Score": f'{x["for"]:g}–{x["against"]:g}',
        "Result": x["result"],
    } for x in reversed(games)])
    st.dataframe(df, use_container_width=True, hide_index=True)


st.title("🏀⚽ Sports Prediction Agent")
st.caption("Free research prototype • NBA + football • phone-friendly")

with st.sidebar:
    st.subheader("Settings")
    sport = st.selectbox("Sport", ["NBA", "Football"])
    league_name = None
    league_id = None
    if sport == "Football":
        league_name = st.selectbox("Football competition", list(FOOTBALL_LEAGUES))
        league_id = FOOTBALL_LEAGUES[league_name]
    st.caption("Data source: ESPN public scoreboard endpoints.")
    st.caption("Refresh data by using the refresh button below.")

st.info(
    "This is an experimental statistical assistant, not a proven betting system. "
    "It does not guarantee outcomes and may return NO PREDICTION when evidence is insufficient."
)

col1, col2 = st.columns([1, 1])
with col1:
    if st.button("🔄 Refresh fixtures and results", use_container_width=True):
        get_upcoming.clear()
        get_recent_results.clear()
        st.rerun()
with col2:
    st.write("")

with st.spinner("Agent is collecting fixtures and recent results..."):
    fixtures = get_upcoming(sport, league_id, days=7)
    results = get_recent_results(sport, league_id, days=35)

history = team_history(results)

st.subheader("Upcoming fixtures")
if fixtures:
    fixture_rows = []
    for item in fixtures:
        try:
            local_date = pd.to_datetime(item["date"], utc=True).strftime("%a %d %b, %H:%M UTC")
        except Exception:
            local_date = item["date"]
        fixture_rows.append({
            "Fixture": f'{item["away"]} at {item["home"]}',
            "Date": local_date,
            "Status": item["status"],
        })
    st.dataframe(pd.DataFrame(fixture_rows), use_container_width=True, hide_index=True)
else:
    st.warning("No upcoming fixtures were returned. You can still enter teams manually.")

st.subheader("Analyse a matchup")
fixture_options = ["Choose a fixture"] + [
    f'{x["away"]} at {x["home"]} — {x["date"][:10]}'
    for x in fixtures
]
selected = st.selectbox("Choose an upcoming fixture", fixture_options)

home_default = ""
away_default = ""
if selected != "Choose a fixture":
    selected_item = fixtures[fixture_options.index(selected) - 1]
    home_default = selected_item["home"]
    away_default = selected_item["away"]

st.markdown("Or enter the teams manually:")
team_names = sorted(history.keys())
c1, c2 = st.columns(2)
with c1:
    home_team = st.text_input("Home team", value=home_default, placeholder="e.g. Boston Celtics")
with c2:
    away_team = st.text_input("Away team", value=away_default, placeholder="e.g. Los Angeles Lakers")

if st.button("🤖 Run agent analysis", type="primary", use_container_width=True):
    if not home_team.strip() or not away_team.strip():
        st.error("Enter or select both teams.")
    elif home_team.strip().casefold() == away_team.strip().casefold():
        st.error("Choose two different teams.")
    else:
        with st.spinner("Checking team histories and calculating estimates..."):
            if sport == "NBA":
                analysis = nba_analysis(home_team.strip(), away_team.strip(), history)
            else:
                analysis = football_analysis(home_team.strip(), away_team.strip(), history)

        st.subheader("Agent report")
        st.write("**Match:**", home_team, "vs", away_team)
        st.write("**Completed games retrieved:**", len(results))

        if not analysis["ready"]:
            st.error("NO PREDICTION")
            st.write(analysis["reason"])
            st.write(f'{home_team}: {analysis["home_n"]} recent games; {away_team}: {analysis["away_n"]} recent games.')
        else:
            if sport == "NBA":
                st.metric("Estimated home win probability", f'{analysis["p_home"] * 100:.1f}%')
                st.metric("Estimated away win probability", f'{analysis["p_away"] * 100:.1f}%')
                st.write(
                    f'**Illustrative projected score:** {home_team} '
                    f'{analysis["expected_home"]:.1f} – {analysis["expected_away"]:.1f} {away_team}'
                )
                st.write(f'**Recent scoring averages:** {home_team} {analysis["home_for"]:.1f} scored / {analysis["home_against"]:.1f} conceded; '
                         f'{away_team} {analysis["away_for"]:.1f} scored / {analysis["away_against"]:.1f} conceded.')
                top_probability = max(analysis["p_home"], analysis["p_away"])
                if min(analysis["home_n"], analysis["away_n"]) < 5 or top_probability < 0.60:
                    st.warning("LOW EVIDENCE: treat this as an informational comparison, not a selection.")
                else:
                    st.warning("Provisional model lean only. This model has not been independently validated.")
            else:
                st.write(f'**Estimated 1X2 probabilities:**')
                c1, c2, c3 = st.columns(3)
                c1.metric("Home win", f'{analysis["p_home"] * 100:.1f}%')
                c2.metric("Draw", f'{analysis["p_draw"] * 100:.1f}%')
                c3.metric("Away win", f'{analysis["p_away"] * 100:.1f}%')
                st.write(f'**Illustrative expected goals:** {home_team} {analysis["home_xg"]:.2f} – {analysis["away_xg"]:.2f} {away_team}')
                st.warning("Provisional Poisson estimate from recent scores only; not a validated betting probability.")

            show_form(home_team, analysis["home_form"])
            show_form(away_team, analysis["away_form"])

st.divider()
st.subheader("What this agent does — and does not do")
st.markdown(
    "- Automatically retrieves fixtures and recent completed results when opened or refreshed.\n"
    "- Compares each team's recent scoring and conceding record.\n"
    "- Uses a transparent provisional NBA scoring model or football Poisson model.\n"
    "- Refuses analysis when either team has fewer than three recent games.\n"
    "- Does **not** currently retrieve verified injuries, starting lineups, odds, or live in-game data.\n"
    "- Does **not** run continuously in the background; the free app refreshes when opened or refreshed."
)
st.caption(
    "Model status: prototype, not trained or calibrated. Historical accuracy from a different notebook "
    "test must not be treated as validation of this app's estimates. Never stake money based only on these outputs."
)
