"""Live News & Press Conference Tracker for FPL Players."""

import datetime
import logging
import os
import re
from typing import Any, Dict, List, Optional, Set
import requests
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)



# Phrases that say a player will not play. Any of them in a search snippet can rule him out.
SEVERE_PHRASES = ["ruled out", "will miss", "out of action", "surgery", "broken", "fracture", "torn",
                  "not available", "sidelined"]
# Wider absence wording, used only to spot stale snippets about a player who is plainly playing.
ABSENCE_PHRASES = SEVERE_PHRASES + ["without", "indefinite", "out for", "miss", "injur", "unavailable"]

# Search results sometimes open with their age ("19 hours ago · ..."); most carry no date.
_SNIPPET_AGE = re.compile(r"^\W*(\d+|an?|one)\s+(minute|min|hour|hr|day|week)s?\s+ago\b", re.IGNORECASE)
_AGE_UNIT_HOURS = {"minute": 1 / 60, "min": 1 / 60, "hour": 1, "hr": 1, "day": 24, "week": 168}


def snippet_age_hours(snippet: str) -> Optional[float]:
    """Hours since a search snippet was published, from a leading "N hours ago", else None."""
    match = _SNIPPET_AGE.match(snippet)
    if not match:
        return None
    count = match.group(1).lower()
    number = 1 if count in ("a", "an", "one") else int(count)
    return number * _AGE_UNIT_HOURS[match.group(2).lower()]


# Firecrawl retired /v1 on 2026-12-10; v2 nests web results under data.web.
FIRECRAWL_SEARCH_URL = "https://api.firecrawl.dev/v2/search"


def _firecrawl_web_results(payload) -> list:
    """Return the web results of a Firecrawl v2 search response."""
    data = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(data, dict):
        web = data.get("web")
        return web if isinstance(web, list) else []
    return []

class PlayerNewsIntel(BaseModel):
    """Structured injury, news, and press conference intelligence for an individual player."""
    player_id: int
    web_name: str
    team_name: str
    status: str = "a"
    chance_of_playing_next_round: Optional[int] = None
    official_fpl_news: str = ""
    news_added: Optional[str] = None
    live_search_snippets: List[str] = Field(default_factory=list)
    risk_level: str = "CLEARED"  # "CLEARED", "DOUBT_75", "DOUBT_50", "RULED_OUT", "MONITOR"
    news_freshness_hours: Optional[float] = None  # Hours since news_added timestamp; None if no timestamp
    sentiment_score: float = 0.0  # -1.0 (bad news), 0.0 (neutral), +1.0 (good news)

    def summary(self) -> str:
        """One-line concise summary of player news state."""
        parts = [f"{self.web_name} ({self.team_name}) - Risk: {self.risk_level}"]
        if self.chance_of_playing_next_round is not None:
            parts.append(f"[{self.chance_of_playing_next_round}% chance]")
        if self.news_freshness_hours is not None:
            age_label = f"{self.news_freshness_hours:.0f}h ago" if self.news_freshness_hours < 72 else "3d+ ago"
            sentiment_label = "(+)" if self.sentiment_score > 0.2 else "(-)" if self.sentiment_score < -0.2 else "(~)"
            parts.append(f"News: {age_label} {sentiment_label}")
        if self.official_fpl_news:
            parts.append(f"FPL: {self.official_fpl_news}")
        if self.live_search_snippets:
            parts.append(f"Latest: {self.live_search_snippets[0]}")
        return " | ".join(parts)


class NewsTracker:
    """Aggregates official FPL availability flags and live press conference updates."""

    def __init__(
        self,
        enable_web_search: Optional[bool] = None,
        firecrawl_api_key: Optional[str] = None,
        tavily_api_key: Optional[str] = None,
        search_timeout: int = 5,
        enable_reddit_news: Optional[bool] = None,
        reddit_subreddits: Optional[str] = None,
    ):
        if enable_web_search is None:
            self.enable_web_search = os.getenv("ENABLE_LIVE_NEWS", "true").lower() in ("true", "1", "yes")
        else:
            self.enable_web_search = enable_web_search

        if enable_reddit_news is None:
            self.enable_reddit_news = os.getenv("ENABLE_REDDIT_NEWS", "true").lower() in ("true", "1", "yes")
        else:
            self.enable_reddit_news = enable_reddit_news

        self.reddit_subreddits = (
            reddit_subreddits
            or os.getenv("REDDIT_SUBREDDITS", "r/FantasyPL")
        ).strip()

        self.firecrawl_api_key = (
            firecrawl_api_key
            or os.getenv("FIRECRAWL_API_KEY", "")
            or tavily_api_key
            or os.getenv("TAVILY_API_KEY", "")
        ).strip()
        self.tavily_api_key = self.firecrawl_api_key
        self.search_timeout = search_timeout
        self._cache: Dict[str, List[str]] = {}

    def _determine_risk_level(self, status: str, chance: Optional[int], news_text: str) -> str:
        """Classify availability risk level based on FPL status and chance."""
        if status in ("i", "s", "u") or chance == 0:
            return "RULED_OUT"
        if chance is not None:
            if chance <= 25:
                return "RULED_OUT"
            if chance == 50:
                return "DOUBT_50"
            if chance == 75:
                return "DOUBT_75"
        if status == "d":
            return "DOUBT_50"
        if news_text:
            return "MONITOR"
        return "CLEARED"

    def _search_web_snippets(self, player_name: str, team_name: str) -> List[str]:
        """Perform a lightweight search for recent press conference / injury updates."""
        if not self.enable_web_search:
            return []

        cache_key = f"{player_name}_{team_name}".lower()
        if cache_key in self._cache:
            return self._cache[cache_key]

        snippets: List[str] = []

        # 1. Firecrawl Search API if configured (strictly filtered to recent 7 days news)
        if self.firecrawl_api_key:
            firecrawl_healthy = False
            # 1a. Club press conference & team news
            try:
                resp = requests.post(
                    FIRECRAWL_SEARCH_URL,
                    headers={
                        "Authorization": f"Bearer {self.firecrawl_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "query": f"{player_name} {team_name} press conference team news injury update",
                        "limit": 2,
                        "tbs": "qdr:w",
                    },
                    timeout=self.search_timeout,
                )
                if resp.status_code == 200:
                    firecrawl_healthy = True
                    data = resp.json()
                    results = _firecrawl_web_results(data)
                    for r in results:
                        if isinstance(r, dict):
                            raw_content = r.get("description") or r.get("markdown") or r.get("snippet") or r.get("title") or ""
                            if raw_content:
                                clean = re.sub(r"\s+", " ", raw_content).strip()
                                snippets.append(clean[:200])
            except Exception as e:
                logger.debug(f"Firecrawl search failed for {player_name}: {e}")

            # 1b. Reddit Community Search (r/FantasyPL and club subreddits for early leaks / news)
            if firecrawl_healthy and self.enable_reddit_news and self.reddit_subreddits:
                sub_list = [s.strip().lstrip("r/") for s in self.reddit_subreddits.split(",") if s.strip()]
                for sub in sub_list[:2]:
                    try:
                        reddit_query = f"site:reddit.com/r/{sub} {player_name} injury OR press conference OR ruled out OR leak"
                        r_resp = requests.post(
                            FIRECRAWL_SEARCH_URL,
                            headers={
                                "Authorization": f"Bearer {self.firecrawl_api_key}",
                                "Content-Type": "application/json",
                            },
                            json={
                                "query": reddit_query,
                                "limit": 2,
                                "tbs": "qdr:w",
                            },
                            timeout=self.search_timeout,
                        )
                        if r_resp.status_code == 200:
                            r_data = r_resp.json()
                            r_results = _firecrawl_web_results(r_data)
                            for r in r_results:
                                if isinstance(r, dict):
                                    title = (r.get("title") or "").strip()
                                    desc = (r.get("description") or r.get("snippet") or "").strip()
                                    combined = f"{title}: {desc}" if title and desc else (title or desc)
                                    if combined:
                                        clean = re.sub(r"\s+", " ", combined).strip()
                                        snippets.append(f"[r/{sub}] {clean[:200]}")
                    except Exception as e:
                        logger.debug(f"Firecrawl Reddit search failed for {player_name} on r/{sub}: {e}")

        # 2. Free DuckDuckGo Lite / HTML search fallback (strictly past week &df=w)
        if not snippets:
            try:
                query = f"{player_name} {team_name} press conference team news"
                url = f"https://html.duckduckgo.com/html/?q={requests.utils.quote(query)}&df=w"
                headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
                resp = requests.get(url, headers=headers, timeout=self.search_timeout)
                if resp.status_code == 200:
                    # Match snippet text in duckduckgo html
                    matches = re.findall(r'<a class="result__snippet[^>]*>(.*?)</a>', resp.text, re.DOTALL)
                    for m in matches[:2]:
                        clean = re.sub(r"<[^>]+>", "", m)
                        clean = re.sub(r"\s+", " ", clean).strip()
                        if clean:
                            snippets.append(clean[:200])
            except Exception as e:
                logger.debug(f"DuckDuckGo news search failed for {player_name}: {e}")

        self._cache[cache_key] = snippets
        return snippets

    @staticmethod
    def _compute_sentiment(text: str) -> float:
        """Lightweight keyword-based sentiment scorer. Returns -1 (bad) to +1 (good)."""
        bad_words = [
            "ruled out", "out for", "hamstring", "injury", "injured", "doubt",
            "injuries", "doubtful", "knocks", "misses", "missed", "missing", "suspension",
            "scan", "knock", "miss", "concern", "unavailable", "suspended",
            "edema", "sprain", "sprained", "sidelined", "broken", "fracture", "torn", "acl", "mcl",
        ]
        good_words = [
            "fit", "trained", "fully fit", "back", "available", "cleared",
            "no concerns", "should be fine", "returns", "ready",
        ]
        # "no doubt" is an idiom, not a fitness doubt.
        text_l = re.sub(r"\bno doubt\b", " ", text.lower())

        def has(word: str) -> bool:
            # Whole words only, so "miss" doesn't match "mission" or "fit" match "benefit".
            return re.search(rf"\b{re.escape(word)}\b", text_l) is not None

        score = 0.0
        for w in bad_words:
            if has(w):
                score -= 0.25
        for w in good_words:
            if has(w):
                score += 0.25
        return round(max(-1.0, min(1.0, score)), 2)

    @staticmethod
    def _mentions_player(text: str, web_name: str) -> bool:
        """True if the text names the player (surname from web_name, e.g. 'N.Jackson' -> 'jackson')."""
        surname = web_name.split(".")[-1].strip().lower()
        if len(surname) < 3:
            surname = web_name.strip().lower()
        return bool(surname) and re.search(rf"\b{re.escape(surname)}\b", text.lower()) is not None

    def build_player_intel(
        self,
        player_id: int,
        web_name: str,
        team_name: str,
        status: str = "a",
        chance_of_playing_next_round: Optional[int] = None,
        official_fpl_news: str = "",
        news_added: Optional[str] = None,
        fetch_live_web: bool = True,
        is_focal: bool = False,
        played_last_gw: Optional[bool] = None,
    ) -> PlayerNewsIntel:
        """Create a PlayerNewsIntel record with live search grounding if warranted.

        ``played_last_gw``: True if he had minutes in the last finished gameweek, False if
        not, None if unknown (search snippets are then trusted as before).
        """
        risk = self._determine_risk_level(status, chance_of_playing_next_round, official_fpl_news)
        snippets: List[str] = []

        # Query web search if player is flagged or is an active focal target/captain
        if fetch_live_web and (risk != "CLEARED" or official_fpl_news or is_focal):
            snippets = self._search_web_snippets(web_name, team_name)

        # Compute freshness in hours from news_added ISO timestamp
        freshness_hours: Optional[float] = None
        if news_added:
            try:
                added_dt = datetime.datetime.fromisoformat(news_added.replace("Z", "+00:00"))
                now_dt = datetime.datetime.now(datetime.timezone.utc)
                freshness_hours = round((now_dt - added_dt).total_seconds() / 3600.0, 1)
            except Exception:
                pass

        # Search results often cover teammates or other clubs. Only snippets that actually
        # name the player may change their risk, whatever FPL already says about them:
        # a teammate's "surgery" must not turn a 75% doubt into ruled out.
        relevant_snippets = [s for s in snippets if self._mentions_player(s, web_name)]

        # GW15 2026-27: an undated "City will be without Haaland for an indefinite period" snippet
        # reached the alerts while FPL had him fully fit, after 90 minutes in GW14. When FPL shows
        # no concern and the player played in the last gameweek, a snippet saying he is out is
        # old news, so it is dropped rather than shown or allowed to rule him out.
        fully_available = (status == "a" and not official_fpl_news
                           and chance_of_playing_next_round in (None, 100))
        if played_last_gw and fully_available:
            relevant_snippets = [
                s for s in relevant_snippets
                if self._compute_sentiment(s) >= 0 and not any(p in s.lower() for p in ABSENCE_PHRASES)
            ]

        # GW16 2026-27: Van Hecke missed GW15 ill; FPL then rated him 75% for GW16, but
        # undated "Van Hecke misses Hull clash" reports of that GW15 absence ruled him out
        # and the Director vetoed him as "ruled out". When FPL has put a figure on a player
        # who missed the last gameweek, absence reports are most likely about that missed
        # game, which FPL has already assessed. They are dropped unless dated after FPL's
        # update, so FPL's figure stands. A player who played keeps them (a fresh knock).
        fpl_assessed = chance_of_playing_next_round is not None and 0 < chance_of_playing_next_round < 100
        if played_last_gw is False and fpl_assessed:
            def newer_than_fpl(s: str) -> bool:
                age = snippet_age_hours(s)
                return age is not None and freshness_hours is not None and age < freshness_hours
            relevant_snippets = [
                s for s in relevant_snippets
                if newer_than_fpl(s) or not any(p in s.lower() for p in ABSENCE_PHRASES)
            ]
        combined_text = " ".join([official_fpl_news] + relevant_snippets)
        sentiment = self._compute_sentiment(combined_text) if combined_text.strip() else 0.0

        # If live snippets indicate definitive breaking news, adjust risk level
        if relevant_snippets:
            # Check for strong negative sentiment or explicit absence phrases
            has_severe = any(p in combined_text.lower() for p in SEVERE_PHRASES)
            if has_severe or sentiment <= -0.75:
                risk = "RULED_OUT"
            elif risk == "CLEARED" and sentiment < 0:
                risk = "MONITOR"

        return PlayerNewsIntel(
            player_id=player_id,
            web_name=web_name,
            team_name=team_name,
            status=status,
            chance_of_playing_next_round=chance_of_playing_next_round,
            official_fpl_news=official_fpl_news,
            news_added=news_added,
            live_search_snippets=relevant_snippets,
            risk_level=risk,
            news_freshness_hours=freshness_hours,
            sentiment_score=sentiment,
        )

    def extract_focal_players_from_bootstrap(
        self,
        bootstrap_data: Dict[str, Any],
        focal_player_ids: Optional[Set[int]] = None,
        played_last_gw: Optional[Set[int]] = None,
    ) -> Dict[int, PlayerNewsIntel]:
        """
        Scan bootstrap elements for player news.
        If focal_player_ids is provided, returns intel for those players plus any flagged players.
        """
        teams_map = {t["id"]: t.get("name", t.get("short_name", "Unknown")) for t in bootstrap_data.get("teams", [])}
        elements = bootstrap_data.get("elements", [])
        intel_map: Dict[int, PlayerNewsIntel] = {}

        for el in elements:
            p_id = el["id"]
            status = el.get("status", "a")
            news = el.get("news", "") or ""
            chance = el.get("chance_of_playing_next_round")
            news_added = el.get("news_added")
            team_name = teams_map.get(el.get("team"), "Unknown")
            web_name = el.get("web_name", "Unknown")

            is_focal = focal_player_ids is not None and p_id in focal_player_ids
            has_news_or_flag = status != "a" or bool(news) or (chance is not None and chance < 100)

            if is_focal or has_news_or_flag:
                intel = self.build_player_intel(
                    player_id=p_id,
                    web_name=web_name,
                    team_name=team_name,
                    status=status,
                    chance_of_playing_next_round=chance,
                    official_fpl_news=news,
                    news_added=news_added,
                    fetch_live_web=is_focal,
                    is_focal=is_focal,
                    played_last_gw=None if played_last_gw is None else p_id in played_last_gw,
                )
                intel_map[p_id] = intel

        return intel_map
