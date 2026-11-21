"""FPL API Client for data retrieval and automated execution with self-healing authentication."""

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from .auth import FPLAuth
from src.state import state_lock

logger = logging.getLogger(__name__)


class FPLClientError(Exception):
    """Base exception for FPL API Client errors."""
    pass


class FPLRateLimitError(FPLClientError):
    """Raised when rate limit is exceeded and retries exhausted."""
    pass


class FPLClient:
    """Client for Fantasy Premier League REST API with caching, PingOne OAuth token refresh, and retry backoff."""

    BASE_URL = "https://fantasy.premierleague.com/api"
    # FPL signs in through PingOne at account.premierleague.com. The old
    # users.premierleague.com password login no longer exists.
    PINGONE_TOKEN_URL = "https://account.premierleague.com/as/token"
    PINGONE_CLIENT_ID = "bfcbaf69-aade-4c1b-8f00-c1cb8a193030"
    RESYNC_HINT = (
        "Log in at https://fantasy.premierleague.com in a browser and re-sync via the "
        "dashboard bookmarklet (/api/auth/sync), or put a fresh FPL_REFRESH_TOKEN in .env."
    )
    CACHE_DIR = Path("data")
    BOOTSTRAP_CACHE_FILE = CACHE_DIR / "bootstrap_cache.json"
    CACHE_TTL_SECONDS = 600  # 10 minutes

    def __init__(
        self,
        auth: Optional[FPLAuth] = None,
        session: Optional[requests.Session] = None,
        cache_dir: Optional[Path] = None,
        client_id: Optional[str] = None,
    ):
        self.auth = auth or FPLAuth()
        self.session = session or requests.Session()
        self.client_id = client_id or self.PINGONE_CLIENT_ID
        self.cache_dir = cache_dir or self.CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bootstrap_cache_path = self.cache_dir / "bootstrap_cache.json"

        # Sync access token to session cookies
        self._sync_session_cookies()

    def _sync_session_cookies(self) -> None:
        """Synchronize current access token to session cookie jar under .premierleague.com domain."""
        if self.auth.access_token:
            clean_token = self.auth.access_token.replace("Bearer ", "").strip()
            self.session.cookies.set("access_token", clean_token, domain=".premierleague.com", path="/")

    def refresh_access_token(self) -> bool:
        with state_lock(self.auth.state_file):
            return self._refresh_access_token_locked()

    def _refresh_access_token_locked(self) -> bool:
        """
        Exchange the refresh token for a new access token.
        PingOne rotates the refresh token on every exchange, so the new pair is saved
        to data/auth_state.json straight away.
        """
        self.auth.reload_refresh_token()
        refresh_token = self.auth.refresh_token
        if not refresh_token:
            logger.warning(f"No FPL refresh token available. {self.RESYNC_HINT}")
            return False

        logger.info("Refreshing FPL access token...")
        payload = {
            "grant_type": "refresh_token",
            "client_id": self.client_id,
            "refresh_token": refresh_token,
        }
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "User-Agent": self.auth.BASE_HEADERS["User-Agent"],
        }
        try:
            resp = requests.post(self.PINGONE_TOKEN_URL, data=payload, headers=headers, timeout=15)
        except requests.exceptions.RequestException as e:
            logger.warning(f"FPL token refresh request failed: {e}")
            return False

        if resp.status_code != 200:
            try:
                error = resp.json().get("error")
            except Exception:
                error = None
            if error == "invalid_grant":
                logger.error(f"FPL refresh token was rejected (invalid_grant). {self.RESYNC_HINT}")
            else:
                logger.warning(f"FPL token refresh failed with HTTP {resp.status_code}: {resp.text[:300]}")
            return False

        data = resp.json()
        new_access = data.get("access_token")
        if not new_access:
            logger.warning("FPL token refresh response did not contain an access_token.")
            return False

        new_refresh = data.get("refresh_token", refresh_token)
        self.auth.update_tokens(
            access_token=new_access,
            refresh_token=new_refresh,
            expires_in=data.get("expires_in", 3600),
        )
        self._sync_session_cookies()
        logger.info("Refreshed FPL access token and saved it to auth_state.json.")
        return True

    def ensure_authenticated(self) -> bool:
        """
        Verify that client has an active, valid access token.
        If token is missing, expired, or within 5 minutes of expiring, automatically refresh it.
        """
        # Adopt a fresher access token another process saved (e.g. a dashboard re-sync)
        if self.auth.reload_access_token():
            self._sync_session_cookies()
        now = time.time()
        # Refresh if no access token or token expires in less than 5 minutes (300 seconds)
        if not self.auth.access_token or (self.auth.token_expiry and (self.auth.token_expiry - now) < 300):
            if self.auth.can_refresh:
                logger.info("FPL access token missing or near expiry. Attempting automated refresh...")
                if self.refresh_access_token():
                    return True
                logger.warning("Automated token refresh failed during ensure_authenticated.")
            return False
        return self.auth.is_authenticated

    def _request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        authenticated: bool = False,
        max_retries: int = 3,
        backoff_factor: float = 1.5,
    ) -> Any:
        """Execute HTTP request with 429 rate limit backoff, 401 token refresh interceptor, and error handling."""
        # Mutations may have committed even if their response was lost. Reconcile instead of replaying.
        read_only = method.upper() in ("GET", "HEAD", "OPTIONS")
        if not read_only:
            max_retries = 1
        url = f"{self.BASE_URL}/{endpoint.lstrip('/')}"
        token_refreshed = False

        for attempt in range(1, max_retries + 1):
            headers = self.auth.get_headers(authenticated=authenticated)
            try:
                response = self.session.request(
                    method=method.upper(),
                    url=url,
                    headers=headers,
                    params=params,
                    json=json_data,
                    timeout=15,
                    allow_redirects=read_only,
                )

                if not read_only and (300 <= response.status_code < 400 or response.status_code == 429):
                    raise FPLClientError(f"Write rejected with HTTP {response.status_code}")

                if response.status_code == 429:
                    retry_after = int(response.headers.get("Retry-After", 2 ** attempt))
                    logger.warning(
                        f"Rate limit 429 hit on {url}. Retrying after {retry_after}s (Attempt {attempt}/{max_retries})"
                    )
                    time.sleep(retry_after)
                    continue

                # 401 / 403 Interceptor & Auto-Retry
                if (response.status_code == 401 or response.status_code == 403) and authenticated:
                    if method.upper() == "GET" and not token_refreshed and self.auth.can_refresh:
                        logger.info(f"Received HTTP {response.status_code} on {url}. Intercepting to refresh token...")
                        if self.refresh_access_token():
                            token_refreshed = True
                            # Replay the original request transparently with new headers
                            new_headers = self.auth.get_headers(authenticated=authenticated)
                            retry_resp = self.session.request(
                                method=method.upper(),
                                url=url,
                                headers=new_headers,
                                params=params,
                                json=json_data,
                                timeout=15,
                            )
                            if retry_resp.status_code not in (401, 403):
                                retry_resp.raise_for_status()
                                return retry_resp.json()
                            response = retry_resp

                    logger.warning(f"Authentication failed on {url} (HTTP {response.status_code}). Ensure FPL_AUTH_TOKEN is valid.")
                    raise FPLClientError(
                        f"Authentication failed ({response.status_code}): Ensure FPL_AUTH_TOKEN is valid."
                    )

                # Fast-fail non-retryable 4xx client errors (404 not found, 400 bad request, etc.)
                if response.status_code == 404:
                    logger.debug(f"Resource not found (404) for {url}")
                    raise FPLClientError(f"Resource not found (404) for {url}")

                if 400 <= response.status_code < 500:
                    logger.warning(f"Client error ({response.status_code}) on {url}")
                    raise FPLClientError(f"Client error ({response.status_code}) for {url}")

                response.raise_for_status()
                if not read_only:
                    # FPL often answers a committed write with an empty or non-JSON body.
                    # Callers confirm writes by reading the live team, so don't treat that as a failure.
                    try:
                        return response.json() if response.content.strip() else {}
                    except ValueError:
                        return {}
                return response.json()

            except FPLClientError:
                raise
            except requests.exceptions.RequestException as exc:
                if attempt == max_retries:
                    logger.error(f"HTTP request failed permanently for {url}: {exc}")
                    raise FPLClientError(f"Request failed for {url}: {exc}") from exc
                sleep_time = backoff_factor ** attempt
                logger.warning(f"Request failed ({exc}), retrying in {sleep_time:.1f}s...")
                time.sleep(sleep_time)

        raise FPLRateLimitError(f"Exceeded max retries for {url}")

    # ==========================================
    # Public GET Endpoints
    # ==========================================

    def get_bootstrap_static(self, force_refresh: bool = False) -> Dict[str, Any]:
        """Fetch bootstrap-static data with 10-minute file-based local cache."""
        now = time.time()
        if not force_refresh and self.bootstrap_cache_path.exists():
            try:
                mtime = self.bootstrap_cache_path.stat().st_mtime
                if (now - mtime) < self.CACHE_TTL_SECONDS:
                    logger.info("Loading bootstrap-static from local cache.")
                    with open(self.bootstrap_cache_path, "r", encoding="utf-8") as f:
                        return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to read bootstrap cache: {e}. Fetching fresh data.")

        logger.info("Fetching fresh bootstrap-static from FPL API.")
        data = self._request("GET", "bootstrap-static/", authenticated=False)

        try:
            with open(self.bootstrap_cache_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save bootstrap cache: {e}")

        return data

    def get_fixtures(self, event: Optional[int] = None) -> List[Dict[str, Any]]:
        """Fetch fixtures, optionally filtered by gameweek event ID."""
        params = {"event": event} if event is not None else None
        return self._request("GET", "fixtures/", params=params, authenticated=False)

    def get_event_live(self, event: int) -> Dict[str, Any]:
        """Fetch per-player stats for one gameweek (public endpoint)."""
        return self._request("GET", f"event/{int(event)}/live/", authenticated=False)

    def get_league_standings(self, league_id: int) -> Dict[str, Any]:
        """Fetch classic mini-league standings and manager metadata."""
        return self._request(
            "GET",
            f"leagues-classic/{league_id}/standings/",
            authenticated=False,
        )

    def get_entry_picks(self, entry_id: int, event_id: int) -> Dict[str, Any]:
        """Fetch manager picks for a specific gameweek event."""
        return self._request(
            "GET",
            f"entry/{entry_id}/event/{event_id}/picks/",
            authenticated=False,
        )

    def get_entry_history(self, entry_id: int) -> Dict[str, Any]:
        """Fetch manager team overall history and gameweek summary."""
        return self._request(
            "GET",
            f"entry/{entry_id}/history/",
            authenticated=False,
        )

    # ==========================================
    # Authenticated Operations
    # ==========================================

    def get_my_team(self, team_id: int) -> Dict[str, Any]:
        """Fetch user squad picks, bank balance, and free transfers available."""
        if not self.auth.is_authenticated:
            raise FPLClientError("Authentication token required to fetch my-team data.")
        return self._request(
            "GET",
            f"my-team/{team_id}/",
            authenticated=True,
        )

    def post_transfers(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Submit transfer operations to FPL API."""
        if not self.auth.is_authenticated:
            raise FPLClientError("Authentication token required to execute transfers.")
        return self._request(
            "POST",
            "transfers/",
            json_data=payload,
            authenticated=True,
        )

    def post_lineup(self, team_id: int, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Submit starting XI lineup, captain, vice-captain, and bench hierarchy."""
        if not self.auth.is_authenticated:
            raise FPLClientError("Authentication token required to submit lineup.")
        return self._request(
            "POST",
            f"my-team/{team_id}/",
            json_data=payload,
            authenticated=True,
        )

    def validate_auth(self, team_id: int) -> Tuple[bool, str]:
        """Verify if authentication token is active and valid for team_id, attempting refresh if needed."""
        if not self.ensure_authenticated():
            return False, "FPL_AUTH_TOKEN is not configured or expired, and refresh failed."
        try:
            self.get_my_team(team_id)
            return True, "Authentication token valid."
        except FPLClientError as e:
            # Attempt a refresh and retry before declaring auth invalid
            if self.auth.can_refresh and self.refresh_access_token():
                try:
                    self.get_my_team(team_id)
                    return True, "Authentication token refreshed and valid."
                except Exception as retry_err:
                    return False, f"Authentication check failed after refresh: {retry_err}"
            return False, f"Authentication check failed: {e}"
        except Exception as e:
            return False, f"Unexpected error during auth check: {e}"
