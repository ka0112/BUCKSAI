"""
BUCKS Sports Watchlist
========================
Edit this file directly to add/remove teams, players, or topics - no code
changes needed elsewhere. sports_bot.py imports these lists as-is.

Two tracking mechanisms, matched to what Sofascore can actually see:

- SOFASCORE_WATCH: teams/tournaments checked against Sofascore's live
  football/cricket/tennis/basketball feeds. Matching is a simple
  case-insensitive substring match against the match's team/tournament
  names - not exact IDs - so small naming variations still match.

- SEARCH_ONLY_TOPICS: everything Sofascore doesn't meaningfully cover
  (individual Olympic disciplines, athletics, combat sports, etc). These
  are checked via web search for recent results instead of live scores.
"""

SOFASCORE_WATCH = {
    "football": {
        # Real Madrid gets the full-thread post-match treatment; everything
        # else here gets a standard 1-3 tweet recap.
        "priority_teams": ["Real Madrid"],
        "teams": [
            "Real Madrid", "Barcelona", "Atletico Madrid", "Real Sociedad",
            "Athletic Club",
            "Manchester City", "Arsenal", "Liverpool", "Chelsea",
            "Manchester United", "Tottenham", "Newcastle United",
            "Bayern Munich", "Bayer Leverkusen", "RB Leipzig", "Borussia Dortmund",
            "Inter Milan", "AC Milan", "Juventus", "Napoli", "AS Roma",
            "Paris Saint-Germain",
        ],
        "tournaments": [
            "LaLiga", "Premier League", "Serie A", "Ligue 1", "Bundesliga",
            "UEFA Champions League", "UEFA Europa League",
            "UEFA Europa Conference League", "UEFA Super Cup",
            "Spanish Super Cup", "Copa del Rey", "FA Cup", "EFL Cup",
            "Community Shield", "Club World Cup",
            "UEFA Euro", "UEFA Nations League", "FIFA World Cup",
            "World Cup Qualification",
        ],
    },
    "cricket": {
        "priority_teams": ["Royal Challengers Bengaluru", "RCB"],
        "teams": [
            "India", "Australia", "England", "New Zealand", "South Africa",
            "West Indies", "Sri Lanka",
            "Royal Challengers Bengaluru", "Mumbai Indians", "Chennai Super Kings",
            "Gujarat Titans", "Delhi Capitals", "Lucknow Super Giants",
            "Punjab Kings", "Kolkata Knight Riders", "Rajasthan Royals",
            "Sunrisers Hyderabad",
        ],
        "tournaments": [
            "Indian Premier League", "Big Bash League", "The Hundred", "SA20",
            "Asia Cup", "ICC T20 World Cup", "ICC Cricket World Cup",
            "World Test Championship",
        ],
    },
    "tennis": {
        "priority_teams": [],
        "players": [
            "Carlos Alcaraz", "Rafael Jodar", "Alexander Zverev", "Arthur Cazaux",
            "Arthur Fery", "Arthur Fils", "Aryna Sabalenka", "Barbora Krejcikova",
            "Ben Shelton", "Federico Cina", "Flavio Cobolli", "Holger Rune",
            "Iga Swiatek", "Jack Draper", "Jacob Fearnley", "Jakub Mensik",
            "Joao Fonseca", "Lorenzo Musetti", "Luca Nardi", "Matteo Arnaldi",
            "Mirra Andreeva", "Naomi Osaka", "Paula Badosa",
        ],
        "tournaments": [
            "ATP", "WTA", "Grand Slam", "Australian Open", "Roland Garros",
            "Wimbledon", "US Open", "Davis Cup",
        ],
    },
}

# Formula 1 has no live-score feed worth polling on Sofascore for this use
# case - race weekends are checked via web search instead.
F1_TOPICS = [
    "Formula 1 race result", "Formula 1 qualifying result",
    "Formula 1 Grand Prix news",
]

# India-focused Olympic/individual sports, tracked via web search since
# Sofascore doesn't meaningfully cover these.
SEARCH_ONLY_TOPICS = [
    "PV Sindhu badminton result", "Lakshya Sen badminton result",
    "Satwiksairaj Rankireddy Chirag Shetty badminton result",
    "HS Prannoy badminton result",
    "India national hockey team result",
    "India women's hockey team result",
    "Saurav Ghosal Abhay Singh squash result",
    "Neeraj Chopra athletics result",
    "India athletics results",
    "Mirabai Chanu weightlifting result",
    "Nikhat Zareen Nitu Ghanghas boxing result",
    "Bajrang Punia wrestling result",
    "India judo results",
    "India karate results",
    "India taekwondo results",
    "India fencing results Bhavani Devi",
    "India Muay Thai results",
    "Manu Bhaker shooting result",
]
