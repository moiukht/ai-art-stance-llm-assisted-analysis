"""
Settings shared by every notebook and module.

Everything that might change between runs lives here so the notebooks stay in sync.
"""
from pathlib import Path

# Folders, created on import.
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # API downloads, never edited
PROCESSED_DIR = DATA_DIR / "processed"
LABEL_DIR = DATA_DIR / "labeling"       # spreadsheets I label by hand
LLM_DIR = DATA_DIR / "llm"              # JSONL checkpoints, so a crashed run can resume
OUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"

for _d in (RAW_DIR, PROCESSED_DIR, LABEL_DIR, LLM_DIR, FIG_DIR, TABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Communities: subreddit name as spelled on Reddit -> its role in the design.
SUBREDDITS = {
    "DefendingAIArt": "pro-AI (one-sided)",
    "ArtistHate": "anti-AI (one-sided)",
    "aiwars": "mixed (debate)",
}
# Fallback anti-AI community in case r/ArtistHate is too small to sample from.
BACKUP_SUBREDDITS = {"antiai": "anti-AI (one-sided)"}

SUB_ORDER = list(SUBREDDITS.keys())   # fixed order for every table and figure

# Collection window and sample sizes.
START_DATE = "2026-05-01"   # inclusive, UTC
END_DATE = "2026-11-01"     # exclusive, UTC, so May-Oct 2026
# I stop 2+ weeks before collection because Arctic Shift re-fetches scores with a ~36 h lag.

TARGET_PER_SUBREDDIT = 1500
ANCHORS_PER_MONTH = 40       # random time points per subreddit-month; raised from 15 because
                             # only ~40% of comments are on text posts
PAGE_SIZE = 100              # API maximum
MAX_PER_THREAD = 25          # so one viral thread can't dominate the sample
MIN_WORDS = 5                # counted on the commenter's own words, quotes removed
TEXT_POSTS_ONLY = True       # on image/link posts there is too little context to code a comment
MIN_POST_WORDS = 10          # a "text post" needs a real body, not just a one-line caption
POST_TEXT_MAX_CHARS = 3000   # longer post bodies are cut and end in "…[truncated]"
PARENT_TEXT_MAX_CHARS = 3000 # same rule for parent comments
MAX_CHARS_FOR_LLM = 10000    # the longest comment in the sample is ~6,800 chars, so in practice
                             # nothing is cut (anything that is ends in "…[truncated]")

# Labeling sets (Section 2 of the annotation guideline).
PILOT_PER_SUB = 10           # 30 pilot items
GOLD_PER_SUB = 80            # 240 gold items
INTRA_RATER_N = 24           # 10% of gold, re-labeled 3+ days later
MAX_GOLD_PER_THREAD = 3      # spreads the gold set across threads

RANDOM_SEED = 868            # fixed so every random step is reproducible (868 = the course number)

# Salt for hashing usernames, so no real username is ever stored.
AUTHOR_SALT = "cmpt868-ai-art-project"

# LLM settings.
LLM_MODEL = "claude-haiku-5-5"
LLM_MAX_TOKENS = 600                  # one label plus a 30-word rationale fits easily
LLM_MAX_WORKERS = 4                   # drop to 2 if the API starts rate-limiting
# USD per million tokens; only used for the cost estimate.
PRICE_INPUT_PER_MTOK = 0.10
PRICE_OUTPUT_PER_MTOK = 0.50

# Bump this whenever the codebook or prompt changes, so each version's labels go to their own file.
# v1 original. v2: post body named as context, NEUTRAL default when unclear (too many NEUTRAL).
# v3: the side a careful reader sees in context, NON_ARGUMENT != NEUTRAL (too many sides).
# v4: v1 stance rules plus rule (7), thread topic or who it replies to is not a side by
#     itself; plus 5 real pilot examples (P005 P006 P013 P021 P025).
# data/llm/prompt_v3.txt was overwritten with the v4 text on 2026-11-21 (notebook 02 was
# re-run with PROMPT_VERSION="v3"); labels_v3.jsonl still came from the real v3 prompt.
PROMPT_VERSION = "v5"   # v3's argument-type text + v4's stance text (same prompt text as v4)

# I'm blind to the subreddit when I label, so Claude is too. Otherwise community
# stereotypes leak into the labels (guideline §1).
SHOW_SUBREDDIT_TO_LLM = False

# Label sets; these have to match the annotation guideline.
ARG_TYPES = [
    "EVIDENCE", "MORAL", "ECONOMIC", "FEAR_RISK", "ART_VALUE",
    "IDENTITY", "PERSONAL_EXPERIENCE", "NON_ARGUMENT", "OTHER",
]
SECONDARY_TYPES = ["NONE"] + [t for t in ARG_TYPES if t not in ("NON_ARGUMENT", "OTHER")]
STANCES = ["PRO_AI", "ANTI_AI", "NEUTRAL"]
YES_NO = ["YES", "NO"]
CONFIDENCE_LEVELS = [1, 2, 3]
ERROR_CAUSES = [
    "SARCASM_IRONY", "MIXED_ARGUMENT", "COMMUNITY_SLANG", "IMPLICIT_CLAIM",
    "MISSING_CONTEXT", "CATEGORY_BOUNDARY", "LLM_OVERREAD", "HUMAN_ERROR",
    "OTHER_CAUSE",
]

# Kappa thresholds for the go/no-go decision (guideline §11).
KAPPA_TARGET_LLM = 0.60
KAPPA_TARGET_INTRA = 0.70
