"""
Downloading a time-spread sample of comments from each subreddit.

I split the window into calendar months, draw ANCHORS_PER_MONTH random time
points in each subreddit-month, and fetch the next PAGE_SIZE comments after each
point. That spreads the sample over days, hours and threads instead of taking
whatever was newest or most upvoted. Raw rows go to data/raw/<subreddit>.jsonl,
so an interrupted download resumes instead of starting over.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

from .arctic_shift import ArcticShiftClient, to_epoch


def month_windows(start: str, end: str) -> list[tuple[int, int, str]]:
    """List of (start_epoch, end_epoch, 'YYYY-MM') per calendar month, clipped to [start, end)."""
    s = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    e = datetime.fromisoformat(end).replace(tzinfo=timezone.utc)
    out = []
    cur = datetime(s.year, s.month, 1, tzinfo=timezone.utc)
    while cur < e:
        nxt = datetime(cur.year + (cur.month == 12), cur.month % 12 + 1, 1, tzinfo=timezone.utc)
        a, b = max(cur, s), min(nxt, e)
        out.append((int(a.timestamp()), int(b.timestamp()), cur.strftime("%Y-%m")))
        cur = nxt
    return out


def collect_subreddit(client: ArcticShiftClient, subreddit: str, start: str, end: str,
                      anchors_per_month: int, page_size: int, seed: int,
                      raw_dir: Path, resume: bool = True) -> Path:
    """Appends sampled comments for one subreddit to data/raw/<sub>.jsonl; returns the path."""
    out_path = Path(raw_dir) / f"{subreddit}.jsonl"
    done_anchors: set[str] = set()
    if resume and out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                try:
                    done_anchors.add(json.loads(line)["_anchor"])
                except (ValueError, KeyError):
                    pass

    window_len = 2 * 86400 if client.date_mode == "epoch" else 86400
    n_new = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for m_start, m_end, label in month_windows(start, end):
            # One RNG per subreddit-month, and draws kept in order (not sorted), so raising
            # anchors_per_month later only adds new random points and keeps the old ones.
            rng = random.Random(f"{seed}-{subreddit}-{label}")
            anchors = [rng.randint(m_start, m_end - 3600) for _ in range(anchors_per_month)]
            for k, anchor in enumerate(anchors):
                key = f"{label}#{k}"
                if key in done_anchors:
                    continue
                rows = client.search_comments(subreddit, anchor, min(anchor + window_len, m_end),
                                              limit=page_size, sort="asc")
                for r in rows:
                    r["_anchor"] = key
                    r["_month"] = label
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_new += len(rows)
                # Mark empty anchors too, otherwise a resumed run would query them again.
                if not rows:
                    f.write(json.dumps({"_anchor": key, "_month": label, "_empty": True}) + "\n")
            print(f"  r/{subreddit} {label}: done")
    print(f"r/{subreddit}: {n_new} new raw comments saved to {out_path.name}")
    return out_path


def load_raw(raw_dir: Path, subreddits: list[str]):
    """All data/raw/<sub>.jsonl files as one DataFrame (placeholder rows for empty anchors skipped)."""
    import pandas as pd
    frames = []
    for sub in subreddits:
        p = Path(raw_dir) / f"{sub}.jsonl"
        if not p.exists():
            print(f"missing raw file for r/{sub}")
            continue
        rows = []
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("_empty"):
                    continue
                d["subreddit"] = sub          # the API's capitalisation varies
                rows.append(d)
        frames.append(pd.DataFrame(rows))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
