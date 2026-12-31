
from __future__ import annotations

import getpass
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .codebook import build_system_prompt, format_item, label_tool


def get_api_key(project_root: Path) -> str:
    """The API key from the environment, then .env, then a hidden prompt, so it never sits in a notebook."""
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    env_file = Path(project_root) / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.strip().startswith("ANTHROPIC_API_KEY"):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        key = getpass.getpass("Paste your Anthropic API key (hidden): ").strip()
        os.environ["ANTHROPIC_API_KEY"] = key
    return key


class LLMLabeler:
    def __init__(self, cfg, extra_examples_path: Path | None = None):
        import anthropic  # local import, so notebooks that never call Claude don't need the package
        self.cfg = cfg
        self.client = anthropic.Anthropic(api_key=get_api_key(cfg.PROJECT_ROOT), max_retries=6)
        self.system_prompt = build_system_prompt(extra_examples_path)
        self.tool = label_tool(cfg)
        self.out_path = Path(cfg.LLM_DIR) / f"labels_{cfg.PROMPT_VERSION}.jsonl"
        self._lock = threading.Lock()

    def label_one(self, row) -> dict:
        cfg = self.cfg
        rec = {"comment_id": row["id"], "prompt_version": cfg.PROMPT_VERSION, "model": cfg.LLM_MODEL}
        for attempt in range(3):
            try:
                resp = self.client.messages.create(
                    model=cfg.LLM_MODEL,
                    max_tokens=cfg.LLM_MAX_TOKENS,
                    # The system prompt is identical for every comment, so caching it cuts cost.
                    system=[{"type": "text", "text": self.system_prompt,
                             "cache_control": {"type": "ephemeral"}}],
                    tools=[self.tool],
                    tool_choice={"type": "tool", "name": "record_label"},
                    messages=[{"role": "user", "content": format_item(row, cfg)}],
                )
                block = next(b for b in resp.content if getattr(b, "type", "") == "tool_use")
                out = dict(block.input)
                self._validate(out)
                u = resp.usage
                rec.update(out)
                rec.update({"input_tokens": getattr(u, "input_tokens", 0) or 0,
                            "output_tokens": getattr(u, "output_tokens", 0) or 0,
                            "cache_read_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
                            "cache_write_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
                            "error": ""})
                return rec
            except StopIteration:
                err = "no tool_use block in response"
            except ValueError as e:             
                err = f"invalid output: {e}"
            except Exception as e:               
                err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
        rec["error"] = err
        return rec

    def _validate(self, out: dict):
        cfg = self.cfg
        if out.get("primary_type") not in cfg.ARG_TYPES:
            raise ValueError(f"primary_type={out.get('primary_type')}")
        if out.get("stance") not in cfg.STANCES:
            raise ValueError(f"stance={out.get('stance')}")
        if out.get("secondary_type") not in cfg.SECONDARY_TYPES or \
                out.get("secondary_type") == out.get("primary_type"):
            out["secondary_type"] = "NONE"
        if out.get("sarcasm") not in cfg.YES_NO:
            out["sarcasm"] = "NO"
        if out.get("confidence") not in ("LOW", "MEDIUM", "HIGH"):
            out["confidence"] = "MEDIUM"
        out["rationale"] = str(out.get("rationale", ""))[:400]

    def done_ids(self) -> set[str]:
        ids = set()
        if self.out_path.exists():
            with open(self.out_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    if not d.get("error"):
                        ids.add(d["comment_id"])
        return ids

    def label_dataframe(self, df: pd.DataFrame, max_workers: int | None = None) -> pd.DataFrame:
        todo = df[~df["id"].isin(self.done_ids())]
        print(f"{len(df) - len(todo)} already labeled, {len(todo)} to go "
              f"(model {self.cfg.LLM_MODEL}, prompt {self.cfg.PROMPT_VERSION}).")
        workers = max_workers or self.cfg.LLM_MAX_WORKERS
        n_err, t0 = 0, time.time()
        with ThreadPoolExecutor(max_workers=workers) as pool, \
                open(self.out_path, "a", encoding="utf-8") as f:
            futures = [pool.submit(self.label_one, r) for _, r in todo.iterrows()]
            for i, fut in enumerate(as_completed(futures), 1):
                rec = fut.result()
                n_err += bool(rec.get("error"))
                with self._lock:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                if i % 50 == 0 or i == len(futures):
                    print(f"  {i}/{len(futures)} done, {n_err} errors, {time.time() - t0:.0f}s")
        if n_err:
            print(f"{n_err} item(s) failed - just run this cell again to retry them.")
        return load_llm_labels(self.out_path, df["id"])


def load_llm_labels(path: Path, ids=None) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df[df["error"].fillna("") == ""].drop_duplicates("comment_id", keep="last")
    if ids is not None:
        df = df[df["comment_id"].isin(set(ids))]
    return df.reset_index(drop=True)


def estimate_cost(df: pd.DataFrame, labeler_or_prompt, cfg) -> dict:
    prompt = labeler_or_prompt if isinstance(labeler_or_prompt, str) else labeler_or_prompt.system_prompt
    chars_per_token = 3.0  
    sys_tokens = len(prompt) / chars_per_token + 400   
    item_tokens = (df["own_text"].str.len().clip(upper=cfg.MAX_CHARS_FOR_LLM)
                   + df["parent_comment"].fillna("").str.len()
                   + df["post_title"].fillna("").str.len()
                   + df["post_text"].fillna("").str.len()).sum() / chars_per_token
    n = len(df)
    inp = n * sys_tokens + item_tokens
    out = n * 90
    usd = inp / 1e6 * cfg.PRICE_INPUT_PER_MTOK + out / 1e6 * cfg.PRICE_OUTPUT_PER_MTOK
    return {"items": n, "input_tokens_est": int(inp), "output_tokens_est": int(out),
            "usd_upper_bound": round(usd, 2)}
