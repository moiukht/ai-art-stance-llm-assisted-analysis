from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd

BOT_NAMES = {"automoderator", "remindmebot", "sneakpeekbot", "savevideobot",
             "repostsleuthbot", "b0trank", "wikisummarizerbot", "auddbot"}
_URL = re.compile(r"https?://\S+|www\.\S+")
_IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)")           # inline gif/image embeds
_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")       # no URL
_WS = re.compile(r"\s+")


def own_text(body: str) -> str:
    """The commenter's own words: quoted lines, images and URLs removed.

    Quotes are someone else's words, so leaving them in would inflate word counts
    and let the quoted argument get coded instead of the reply.
    """
    if not isinstance(body, str):
        return ""
    lines = [ln for ln in body.splitlines() if not ln.lstrip().startswith(">")]
    t = "\n".join(lines)
    t = _IMG.sub(" ", t)
    t = _MD_LINK.sub(r"\1", t)
    t = _URL.sub(" ", t)
    t = t.replace("&amp;", "&").replace("&gt;", ">").replace("&lt;", "<").replace("&#x200B;", "")
    return _WS.sub(" ", t).strip()


TRUNC_MARK = " …[truncated]"


def clip(text: str, max_chars: int) -> str:
    """Cuts text to max_chars and marks the cut, so a truncated sentence isn't read as the whole point."""
    text = text if isinstance(text, str) else ""
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + TRUNC_MARK


def hash_author(name, salt: str) -> str:
    """Salted 12-char hash, so I can count unique authors without storing usernames."""
    if not isinstance(name, str) or name in ("", "[deleted]"):
        return "deleted"
    return hashlib.sha256((salt + name).encode()).hexdigest()[:12]


def _meta(row, key):
    m = row.get("_meta")
    return m.get(key) if isinstance(m, dict) else None


def is_bot(name) -> bool:
    """Known bots plus any account ending in "bot" (may catch the odd human with that name)."""
    if not isinstance(name, str):
        return False
    n = name.lower()
    return n in BOT_NAMES or n.endswith("bot") or n.endswith("-bot")


def clean_comments(raw: pd.DataFrame, min_words: int, salt: str):
    """
    Returns (clean_df, report_df). I count every dropped comment by reason because
    the deletion/removal rates per community are worth reporting in their own right.
    """
    df = raw.copy()
    df = df.drop_duplicates(subset="id")
    n0 = df.groupby("subreddit").size().rename("raw_unique")

    body = df["body"].fillna("")
    removal = df.apply(lambda r: _meta(r, "removal_type"), axis=1)
    deleted_later = df.apply(lambda r: bool(_meta(r, "was_deleted_later")), axis=1)

    reasons = pd.Series("kept", index=df.index)
    is_gone = body.isin(["[deleted]", "[removed]"]) | removal.notna() | deleted_later
    reasons[is_gone] = "deleted_or_removed"
    bot = df["author"].apply(is_bot)
    reasons[(reasons == "kept") & bot] = "bot"
    mod_note = df.get("distinguished", pd.Series(None, index=df.index)).eq("moderator") \
        | df.get("stickied", pd.Series(False, index=df.index)).fillna(False).astype(bool)
    reasons[(reasons == "kept") & mod_note] = "moderator_notice"

    df["own_text"] = body.apply(own_text)
    df["n_words"] = df["own_text"].str.split().str.len().fillna(0).astype(int)
    reasons[(reasons == "kept") & (df["n_words"] < min_words)] = "too_short"

    # Identical text within a subreddit is spam, bots or copy-paste chains, not separate opinions.
    dup_text = df.assign(_k=df["own_text"].str.lower()).duplicated(subset=["subreddit", "_k"])
    reasons[(reasons == "kept") & dup_text] = "duplicate_text"

    df["drop_reason"] = reasons
    report = (df.groupby(["subreddit", "drop_reason"]).size().unstack(fill_value=0)
                .join(n0))
    for col in ["kept", "deleted_or_removed", "bot", "moderator_notice", "too_short", "duplicate_text"]:
        if col not in report:
            report[col] = 0
    report["pct_deleted_or_removed"] = (100 * report["deleted_or_removed"] / report["raw_unique"]).round(1)
    report = report[["raw_unique", "deleted_or_removed", "pct_deleted_or_removed", "bot",
                     "moderator_notice", "too_short", "duplicate_text", "kept"]]

    keep = df[df["drop_reason"] == "kept"].copy()
    keep["author_hash"] = keep["author"].apply(lambda a: hash_author(a, salt))
    keep["created_utc"] = pd.to_numeric(keep["created_utc"], errors="coerce").astype("int64")
    keep["created_at"] = pd.to_datetime(keep["created_utc"], unit="s", utc=True)
    keep["month"] = keep["created_at"].dt.strftime("%Y-%m")
    keep["score"] = pd.to_numeric(keep["score"], errors="coerce")
    keep["is_top_level"] = keep["parent_id"].astype(str).str.startswith("t3_")
    cols = ["id", "subreddit", "month", "created_utc", "created_at", "link_id", "parent_id",
            "is_top_level", "author_hash", "score", "body", "own_text", "n_words"]
    return keep[cols].reset_index(drop=True), report


def keep_text_post_comments(df: pd.DataFrame, client, min_post_words: int):
    """
    Keeps comments on text posts with at least `min_post_words` words of body.
    Returns (kept_df, report_df).

    Comments under image, video and link posts often react to something neither
    I nor Claude can see, which made them close to impossible to code in the pilot.
    """
    posts = pd.DataFrame(client.posts_by_ids(df["link_id"].unique().tolist()))
    for c in ["id", "is_self", "selftext"]:
        if c not in posts:
            posts[c] = np.nan
    posts = posts.drop_duplicates("id")
    words = posts["selftext"].fillna("").apply(own_text).str.split().str.len().fillna(0)
    is_text = posts["is_self"].fillna(False).astype(bool) & (words >= min_post_words)
    text_ids = set("t3_" + posts.loc[is_text, "id"].astype(str))

    keep_mask = df["link_id"].isin(text_ids)
    report = pd.DataFrame({
        "comments_before": df.groupby("subreddit").size(),
        "comments_on_text_posts": df[keep_mask].groupby("subreddit").size(),
        "threads_before": df.groupby("subreddit")["link_id"].nunique(),
        "text_post_threads": df[keep_mask].groupby("subreddit")["link_id"].nunique(),
    }).fillna(0).astype(int)
    report["pct_comments_kept"] = (100 * report["comments_on_text_posts"]
                                   / report["comments_before"]).round(1)
    return df[keep_mask].reset_index(drop=True), report


def sample_balanced(df: pd.DataFrame, target_per_sub: int, max_per_thread: int,
                    seed: int) -> pd.DataFrame:
    """
    Per subreddit: cap each thread, then take an equal share from every month,
    topping up from other months when one runs short. The month quota keeps a
    single busy month (e.g. a drama week) from dominating.
    """
    out = []
    for sub, g in df.groupby("subreddit"):
        g = g.sample(frac=1.0, random_state=seed)                 # shuffle first so the cap keeps a random subset
        g = g[g.groupby("link_id").cumcount() < max_per_thread]
        months = sorted(g["month"].unique())
        quota = int(np.ceil(target_per_sub / max(1, len(months))))
        first = g.groupby("month", group_keys=False).head(quota)
        if len(first) >= target_per_sub:
            chosen = first.sample(n=target_per_sub, random_state=seed)
        else:
            rest = g.drop(first.index)
            chosen = pd.concat([first, rest.head(target_per_sub - len(first))])
        if len(chosen) < target_per_sub:
            print(f"  WARNING r/{sub}: only {len(chosen)} usable comments "
                  f"(target {target_per_sub}). Increase ANCHORS_PER_MONTH and re-run collection.")
        out.append(chosen)
    return pd.concat(out).sort_values(["subreddit", "created_utc"]).reset_index(drop=True)


def add_context(df: pd.DataFrame, client, salt: str, post_max_chars: int = 3000,
                parent_max_chars: int = 3000) -> pd.DataFrame:
    """Adds the post (title, body, score, time) and the parent comment's text to each comment.

    A reply like "exactly" can't be coded without knowing what it answers.
    """
    posts = pd.DataFrame(client.posts_by_ids(df["link_id"].unique().tolist()))
    if posts.empty:
        posts = pd.DataFrame(columns=["id", "title", "selftext", "score", "num_comments",
                                      "created_utc", "link_flair_text"])
    for c in ["title", "selftext", "score", "num_comments", "created_utc", "link_flair_text"]:
        if c not in posts:
            posts[c] = np.nan
    posts = posts.drop_duplicates("id")
    posts = posts.rename(columns={"id": "post_id", "title": "post_title", "selftext": "post_text",
                                  "score": "post_score", "num_comments": "post_num_comments",
                                  "created_utc": "post_created_utc",
                                  "link_flair_text": "post_flair"})
    posts = posts[["post_id", "post_title", "post_text", "post_score", "post_num_comments",
                   "post_created_utc", "post_flair"]]
    out = df.copy()
    out["post_id"] = out["link_id"].str.replace("t3_", "", regex=False)
    out = out.merge(posts, on="post_id", how="left")
    out["post_title"] = out["post_title"].fillna("[title unavailable]")
    out["post_text"] = out["post_text"].fillna("").apply(own_text).apply(clip, max_chars=post_max_chars)

    parent_ids = out.loc[~out["is_top_level"], "parent_id"].unique().tolist()
    parents = pd.DataFrame(client.comments_by_ids(parent_ids))
    if not parents.empty and "body" in parents:
        parents["parent_text"] = parents["body"].apply(own_text).apply(clip, max_chars=parent_max_chars)
        pmap = dict(zip("t1_" + parents["id"].astype(str), parents["parent_text"]))
    else:
        pmap = {}
    out["parent_comment"] = out["parent_id"].map(pmap)
    out.loc[out["is_top_level"], "parent_comment"] = ""
    out["parent_comment"] = out["parent_comment"].fillna("[parent comment unavailable]")
    out.loc[out["parent_comment"].isin(["[deleted]", "[removed]"]), "parent_comment"] = \
        "[parent comment unavailable]"

    # Early comments are seen by more people, so the upvote models control for this.
    out["post_created_utc"] = pd.to_numeric(out["post_created_utc"], errors="coerce")
    out["minutes_after_post"] = ((out["created_utc"] - out["post_created_utc"]) / 60).clip(lower=0)
    return out
