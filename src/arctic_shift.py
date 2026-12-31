from __future__ import annotations

import time
import random
from datetime import datetime, timezone

import requests

BASE_URL = "https://arctic-shift.photon-reddit.com"
USER_AGENT = "cmpt868-course-project (academic, non-commercial)"


class ArcticShiftError(RuntimeError):
    pass


def to_epoch(value) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    dt = datetime.fromisoformat(str(value))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def _strip_prefix(item_id: str) -> str:
    return item_id.split("_", 1)[1] if "_" in str(item_id) else str(item_id)


class ArcticShiftClient:
    def __init__(self, timeout: int = 90, max_retries: int = 8, pause: float = 1.5,
                 verbose: bool = True):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        self.timeout = timeout
        self.max_retries = max_retries
        self.pause = pause           
        self.verbose = verbose
        self.n_calls = 0
        self.date_mode = "epoch"      

    def _get(self, path: str, params: dict):
        url = BASE_URL + path
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                r = self.session.get(url, params=params, timeout=self.timeout)
                self.n_calls += 1
            except requests.RequestException as e:
                last_err = e
                self._sleep_backoff(attempt, f"network error: {e}")
                continue

            remaining = r.headers.get("X-RateLimit-Remaining")
            reset = r.headers.get("X-RateLimit-Reset")
            if remaining is not None and str(remaining).strip() == "0" and reset:
                wait = self._seconds_until(reset)
                if self.verbose:
                    print(f"  rate limit reached, waiting {wait:.0f}s")
                time.sleep(wait)

            if r.status_code == 200:
                try:
                    payload = r.json()
                except ValueError:
                    last_err = ArcticShiftError("response was not JSON")
                    self._sleep_backoff(attempt, "bad JSON")
                    continue
                if isinstance(payload, dict) and payload.get("error"):
                    msg = str(payload["error"])
                    if "timed out" in msg.lower() or "timeout" in msg.lower():
                        raise QueryTimeout(msg)
                    raise ArcticShiftError(msg)
                time.sleep(self.pause)
                if isinstance(payload, dict):
                    return payload.get("data", [])
                return payload

            text = r.text[:300]
            if r.status_code in (400, 422):
                if "timed out" in text.lower() or "timeout" in text.lower():
                    raise QueryTimeout(text)
                raise ArcticShiftError(f"HTTP {r.status_code}: {text}")
            if r.status_code == 429:
                wait = self._seconds_until(reset) if reset else min(60, 5 * attempt)
                self._sleep(wait, f"HTTP 429 (rate limited)")
                continue
            last_err = ArcticShiftError(f"HTTP {r.status_code}: {text}")
            self._sleep_backoff(attempt, f"HTTP {r.status_code}")
        raise ArcticShiftError(f"giving up after {self.max_retries} tries: {last_err}")

    def _sleep_backoff(self, attempt: int, why: str):
        wait = min(120, 2 ** attempt) + random.uniform(0, 1.5)
        self._sleep(wait, why)

    def _sleep(self, wait: float, why: str):
        if self.verbose:
            print(f"  {why} -> retrying in {wait:.0f}s")
        time.sleep(wait)

    @staticmethod
    def _seconds_until(reset_value) -> float:
        try:
            reset = float(reset_value)
        except (TypeError, ValueError):
            return 10.0
        now = time.time()
        wait = reset - now if reset > 1e9 else reset
        return max(1.0, min(wait + 1, 300.0))

    def _fmt_time(self, epoch: int) -> str | int:
        if self.date_mode == "epoch":
            return int(epoch)
        return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d")

    def search_comments(self, subreddit: str, after, before, limit: int = 100,
                        sort: str = "asc") -> list[dict]:
        a, b = to_epoch(after), to_epoch(before)
        params = {
            "subreddit": subreddit,
            "after": self._fmt_time(a),
            "before": self._fmt_time(b),
            "limit": int(limit),
            "sort": sort,
        }
        for attempt in range(1, 7):
            try:
                return self._get("/api/comments/search", params)
            except QueryTimeout:
                self._sleep(min(300, 15 * 2 ** (attempt - 1)) + random.uniform(0, 5),
                            f"server timeout (attempt {attempt}/6)")
        if limit > 25:
            return self.search_comments(subreddit, a, b, limit=limit // 2, sort=sort)
        raise QueryTimeout(f"r/{subreddit}: server kept timing out; re-run the cell later "
                           "(downloads already saved are kept)")

    def posts_by_ids(self, ids: list[str], batch: int = 100) -> list[dict]:
        return self._by_ids("/api/posts/ids", ids, batch)

    def comments_by_ids(self, ids: list[str], batch: int = 100) -> list[dict]:
        return self._by_ids("/api/comments/ids", ids, batch)

    def _by_ids(self, path: str, ids: list[str], batch: int) -> list[dict]:
        clean = sorted({_strip_prefix(i) for i in ids if i})
        out: list[dict] = []
        for i in range(0, len(clean), batch):
            chunk = clean[i:i + batch]
            try:
                out.extend(self._get(path, {"ids": ",".join(chunk)}) or [])
            except ArcticShiftError as e:
                if self.verbose:
                    print(f"  skipped a batch of {len(chunk)} ids: {e}")
        return out

    def check_connection(self, subreddit: str, day: str) -> dict:
        start = to_epoch(day) + 12 * 3600          # noon UTC
        end = start + 6 * 3600
        try:
            rows = self.search_comments(subreddit, start, end, limit=10)
        except ArcticShiftError as e:
            rows, err = [], str(e)
        else:
            err = ""
        ok_epoch = bool(rows) and all(start <= int(r.get("created_utc", 0)) < end for r in rows)
        if not ok_epoch:
            self.date_mode = "date"
            rows = self.search_comments(subreddit, to_epoch(day), to_epoch(day) + 86400, limit=10)
        return {"reachable": bool(rows), "time_filter_mode": self.date_mode,
                "n_test_rows": len(rows), "error": err,
                "example": (rows[0].get("body", "")[:120] if rows else "")}


class QueryTimeout(ArcticShiftError):
    pass
