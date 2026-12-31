"""
Writing the spreadsheets I label by hand, and reading them back.

The label columns use dropdowns so a code can't be misspelled, and each workbook
has a Codebook tab so I don't have to switch to the guideline for every item.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

YELLOW = PatternFill("solid", fgColor="FFF4C2")
GREY = PatternFill("solid", fgColor="E8E8E8")

CODE_REFERENCE = [
    ("EVIDENCE", "Facts, data, law, court rulings, how the technology works, verifiable precedent"),
    ("MORAL", "Right and wrong: consent, theft, fairness, rights, honesty, respect"),
    ("ECONOMIC", "Money, jobs, income, cost, markets, productivity - as a present/structural fact"),
    ("FEAR_RISK", "Warning of future harm, loss or danger"),
    ("ART_VALUE", "What counts as art/an artist: effort, skill, intent, creativity, quality, 'soul'"),
    ("IDENTITY", "Us vs them: who belongs; labels and attacks on a camp as a group"),
    ("PERSONAL_EXPERIENCE", "The commenter's own life or work offered as support"),
    ("NON_ARGUMENT", "No reason given: jokes, insults at a person, bare agreement, questions, off-topic"),
    ("OTHER", "An argument is made but no code fits (write a note)"),
    ("", ""),
    ("PRO_AI", "Supports AI art or argues against its critics"),
    ("ANTI_AI", "Opposes AI art or defends artists/critics against AI users"),
    ("NEUTRAL", "No side can be inferred, both sides weighed evenly, or off-topic"),
    ("", ""),
    ("sarcasm", "YES if the intended meaning differs from the literal words"),
    ("needs_context", "YES if you needed the post title/body or parent comment to decide"),
    ("confidence", "3 = any careful coder agrees, 2 = tie-breaker decided, 1 = guessing"),
]


def make_label_sets(df: pd.DataFrame, cfg) -> dict[str, pd.DataFrame]:
    """Pilot (30), gold (240) and intra-rater (24) sets with anonymous item IDs.

    Pilot items are removed before the gold set is drawn, so tuning the prompt on the
    pilot can't leak into the gold evaluation. Item IDs hide the subreddit, and the
    shuffle mixes communities, so I label blind to where a comment came from.
    """
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    pilot_parts, gold_parts = [], []
    for sub in cfg.SUB_ORDER:
        g = df[df["subreddit"] == sub].sample(frac=1.0, random_state=cfg.RANDOM_SEED)
        pilot = g.head(cfg.PILOT_PER_SUB)
        rest = g.drop(pilot.index)
        rest = rest[rest.groupby("link_id").cumcount() < cfg.MAX_GOLD_PER_THREAD]  # spread over threads
        gold = rest.head(cfg.GOLD_PER_SUB)
        pilot_parts.append(pilot)
        gold_parts.append(gold)
    pilot = pd.concat(pilot_parts).sample(frac=1.0, random_state=cfg.RANDOM_SEED + 1)
    gold = pd.concat(gold_parts).sample(frac=1.0, random_state=cfg.RANDOM_SEED + 2)
    pilot = pilot.assign(item_id=[f"P{i:03d}" for i in range(1, len(pilot) + 1)], label_set="pilot")
    gold = gold.assign(item_id=[f"G{i:03d}" for i in range(1, len(gold) + 1)], label_set="gold")

    per_sub = max(1, cfg.INTRA_RATER_N // len(cfg.SUB_ORDER))
    intra = (gold.sample(frac=1.0, random_state=cfg.RANDOM_SEED + 4)
                 .groupby("subreddit").head(per_sub)
                 .sample(frac=1.0, random_state=cfg.RANDOM_SEED + 3))
    intra = intra.assign(gold_item_id=intra["item_id"],
                         item_id=[f"R{i:03d}" for i in range(1, len(intra) + 1)],
                         label_set="intra")
    _ = rng  # unused
    return {"pilot": pilot.reset_index(drop=True), "gold": gold.reset_index(drop=True),
            "intra": intra.reset_index(drop=True)}


LABEL_COLS = ["primary_type", "secondary_type", "stance", "sarcasm", "needs_context",
              "confidence", "notes"]


def write_label_sheet(items: pd.DataFrame, path: Path, cfg, overwrite: bool = False) -> bool:
    """Writes one labeling workbook; returns False instead of overwriting one that exists,
    since it may already hold hours of labels."""
    path = Path(path)
    if path.exists() and not overwrite:
        print(f"  {path.name} already exists - NOT overwritten (your labels are safe).")
        return False

    wb = Workbook()
    ws = wb.active
    ws.title = "Label"
    headers = ["item_id", "post_title", "post_text", "parent_comment", "comment_text"] + LABEL_COLS
    ws.append(headers)
    for _, r in items.iterrows():
        parent = r.get("parent_comment", "")
        parent = "(top-level comment: no parent)" if parent == "" else parent
        body = r.get("post_text", "") or "(no post body: link/image post)"
        ws.append([r["item_id"], r.get("post_title", ""), body, parent, r["own_text"],
                   None, "NONE", None, None, None, None, None])

    widths = {"A": 9, "B": 30, "C": 45, "D": 40, "E": 70, "F": 22, "G": 22, "H": 12,
              "I": 10, "J": 14, "K": 11, "L": 30}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = GREY
    n = len(items) + 1
    for row in ws.iter_rows(min_row=2, max_row=n):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        for cell in row[5:]:
            cell.fill = YELLOW
    ws.freeze_panes = "F2"

    def dv(options, col):
        v = DataValidation(type="list", formula1='"' + ",".join(map(str, options)) + '"',
                           allow_blank=True, showDropDown=False)
        v.error = "Pick a value from the list"
        v.errorTitle = "Invalid code"
        ws.add_data_validation(v)
        v.add(f"{col}2:{col}{n}")

    dv(cfg.ARG_TYPES, "F")
    dv(cfg.SECONDARY_TYPES, "G")
    dv(cfg.STANCES, "H")
    dv(cfg.YES_NO, "I")
    dv(cfg.YES_NO, "J")
    dv(cfg.CONFIDENCE_LEVELS, "K")

    ref = wb.create_sheet("Codebook")
    ref.append(["Code / field", "Meaning (full rules: annotation guideline)"])
    for a, b in CODE_REFERENCE:
        ref.append([a, b])
    ref.column_dimensions["A"].width = 24
    ref.column_dimensions["B"].width = 95
    for cell in ref[1]:
        cell.font = Font(bold=True)
    wb.save(path)
    print(f"  wrote {path.name} ({len(items)} items)")
    return True


def read_label_sheet(path: Path, cfg, strict: bool = True) -> pd.DataFrame:
    """My labels from a filled-in sheet, with codes upper-cased.

    Prints every invalid or missing cell; with strict=True it then stops, so a typo
    can't quietly lower the kappa.
    """
    df = pd.read_excel(path, sheet_name="Label", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    for c in ["primary_type", "secondary_type", "stance", "sarcasm", "needs_context"]:
        df[c] = df[c].fillna("").str.strip().str.upper()
    df["secondary_type"] = df["secondary_type"].replace("", "NONE")
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df["notes"] = df["notes"].fillna("")

    problems = []
    checks = {"primary_type": cfg.ARG_TYPES, "secondary_type": cfg.SECONDARY_TYPES,
              "stance": cfg.STANCES, "sarcasm": cfg.YES_NO, "needs_context": cfg.YES_NO}
    for col, allowed in checks.items():
        bad = df[~df[col].isin(allowed)]
        for _, r in bad.iterrows():
            problems.append((r["item_id"], col, r[col] or "(empty)"))
    for _, r in df[~df["confidence"].isin(cfg.CONFIDENCE_LEVELS)].iterrows():
        problems.append((r["item_id"], "confidence", r["confidence"]))
    same = df[(df["secondary_type"] == df["primary_type"]) & (df["secondary_type"] != "NONE")]
    for _, r in same.iterrows():
        problems.append((r["item_id"], "secondary_type", "same as primary"))

    if problems:
        print(f"{len(problems)} problem(s) in {Path(path).name}:")
        for p in problems[:40]:
            print(f"   {p[0]}: {p[1]} = {p[2]}")
        if strict:
            raise ValueError("Fix the cells listed above in the spreadsheet, save it, and re-run this cell.")
    else:
        print(f"{Path(path).name}: all {len(df)} rows complete and valid.")
    df["confidence"] = df["confidence"].astype("Int64")
    return df[["item_id"] + LABEL_COLS]


def write_disagreement_sheet(dis: pd.DataFrame, path: Path, cfg, overwrite: bool = False) -> bool:
    """Sheet of gold items where Claude and I disagree, for coding an error cause per row (RQ3)."""
    path = Path(path)
    if path.exists() and not overwrite:
        print(f"  {path.name} already exists - NOT overwritten (your review is safe).")
        return False
    wb = Workbook()
    ws = wb.active
    ws.title = "Review"
    headers = ["item_id", "post_title", "post_text", "parent_comment", "comment_text",
               "human_primary", "llm_primary", "human_stance", "llm_stance",
               "llm_rationale", "error_cause", "review_notes"]
    ws.append(headers)
    for _, r in dis.iterrows():
        ws.append([r["item_id"], r["post_title"], r.get("post_text", "") or "(no post body)",
                   r["parent_comment"] or "(top-level)",
                   r["own_text"], r["primary_type_human"], r["primary_type_llm"],
                   r["stance_human"], r["stance_llm"], r["rationale"], None, None])
    for col, w in {"A": 9, "B": 30, "C": 40, "D": 34, "E": 60, "F": 18, "G": 18, "H": 11,
                   "I": 11, "J": 45, "K": 22, "L": 30}.items():
        ws.column_dimensions[col].width = w
    n = len(dis) + 1
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = GREY
    for row in ws.iter_rows(min_row=2, max_row=n):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        row[10].fill = YELLOW
        row[11].fill = YELLOW
    v = DataValidation(type="list", formula1='"' + ",".join(cfg.ERROR_CAUSES) + '"', allow_blank=True)
    ws.add_data_validation(v)
    v.add(f"K2:K{n}")
    ws.freeze_panes = "F2"
    wb.save(path)
    print(f"  wrote {path.name} ({len(dis)} disagreements to review)")
    return True


def read_disagreement_sheet(path: Path, cfg) -> pd.DataFrame:
    """The review sheet as a DataFrame; prints how many rows have an error cause so far."""
    df = pd.read_excel(path, sheet_name="Review", dtype=str)
    df["error_cause"] = df["error_cause"].fillna("").str.strip().str.upper()
    done = df[df["error_cause"].isin(cfg.ERROR_CAUSES)]
    print(f"{len(done)} of {len(df)} disagreements have an error_cause.")
    return df
