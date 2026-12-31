"""
The codebook as Claude sees it; this file is the prompt.

It has to stay in step with the annotation guideline I label with. Any change to a
definition or rule goes into the guideline's change log too, and PROMPT_VERSION in
config.py gets bumped so the old labels aren't overwritten.
"""
from __future__ import annotations

import json
from pathlib import Path

DEFINITIONS = {
    "EVIDENCE": (
        "Supports the position with something checkable: facts, numbers, studies, laws, court "
        "rulings, a technical explanation of how the models work, or a concrete historical "
        "precedent stated as fact. A claim with no checkable support is NOT evidence; code what "
        "it appeals to instead."),
    "MORAL": (
        "Argues from right and wrong: consent, theft, fairness, rights, honesty, respect, what "
        "people deserve or owe each other. ('It isn't real art' is ART_VALUE, not MORAL.)"),
    "ECONOMIC": (
        "Argues from money and work as they are now or structurally: jobs, commissions, income, "
        "prices, cost savings, markets, productivity, who profits."),
    "FEAR_RISK": (
        "Warns of a future harm, loss or danger: what will happen if AI art spreads or is not "
        "stopped (job collapse framed as a threat, nobody learning to draw, deepfakes, the "
        "internet flooded)."),
    "ART_VALUE": (
        "Argues about what counts as art, an artist or creativity: effort, skill, intent, "
        "expression, originality, quality, 'soul', or whether prompting is a craft / AI is just "
        "a tool."),
    "IDENTITY": (
        "Frames the issue as us versus them: appeals to group membership or loyalty, or "
        "characterizes the other camp AS A GROUP to discredit it ('antis', 'AI bros', "
        "'luddites', 'prompters', 'real artists'). A group word used in passing while making "
        "another argument does not make it IDENTITY."),
    "PERSONAL_EXPERIENCE": (
        "The commenter offers their own life, work or first-hand observation as the support "
        "('I lost two clients', 'as an illustrator', 'I use it for')."),
    "NON_ARGUMENT": (
        "Gives no reason for any position: jokes, memes, reactions, insults aimed at a single "
        "person, bare agreement/disagreement ('this', 'exactly'), genuine questions, meta-talk, "
        "off-topic remarks, bare links. A rhetorical question that implies a claim IS an "
        "argument - code the implied claim."),
    "OTHER": (
        "An argument is made but none of the codes above fits (e.g. environmental cost of AI). "
        "Use rarely."),
}

TIE_BREAKERS = """\
- ECONOMIC vs FEAR_RISK: present or structural fact about money/work -> ECONOMIC; a warning of future loss framed as a threat -> FEAR_RISK.
- MORAL vs ART_VALUE: what people owe each other (consent, theft, honesty) -> MORAL; what art is or whether it is good -> ART_VALUE.
- IDENTITY vs NON_ARGUMENT: insult aimed at a camp as a group -> IDENTITY; insult at one person or a joke with no group target -> NON_ARGUMENT.
- EVIDENCE vs PERSONAL_EXPERIENCE: first-hand story -> PERSONAL_EXPERIENCE; public, checkable fact -> EVIDENCE.
- Historical analogy: stated as factual precedent -> EVIDENCE; used to argue what counts as art -> ART_VALUE.
- Quoted text (lines that were quotes of someone else) is context only; code what the commenter adds.
- Two equal arguments: primary = the one stated first; the other is secondary.
- Agreement replies ('this', 'exactly', 'well said') -> NON_ARGUMENT; their stance follows the parent they endorse.
- Not English or unreadable -> NON_ARGUMENT, NEUTRAL."""

STANCE_RULES = """PRO_AI  = supports using, accepting or defending generative AI in art, or argues against its critics.
ANTI_AI = opposes generative AI in art, or defends artists/critics against AI users.
NEUTRAL = no side can be inferred, both sides weighed evenly, or off-topic.
Rules: (1) attacking one side supports the other; (2) read sarcasm for its intended meaning;
(3) use the parent comment to decode short replies - 'exactly' takes the stance of what it endorses;
(4) condemning behaviour (e.g. harassment) is NEUTRAL unless framed as typical of one camp;
(5) a mixed position goes to its conclusion; (6) if you cannot tell, NEUTRAL - never guess from tone;
(7) the thread's topic or who the comment replies to is not a side by itself - the comment has to show one."""

EXAMPLES = [
    # (title, parent, comment, primary, secondary, stance, sarcasm). All invented, so no
    # gold item can leak into the prompt.
    ("Court tosses artists' claims against image generator", "",
     "Read the ruling. The judge said the outputs weren't shown to be substantially similar to any plaintiff's work.",
     "EVIDENCE", "NONE", "PRO_AI", "NO"),
    ("My portfolio was in the training set", "",
     "Nobody asked me. Nobody paid me. And now it's competing with me for the same clients.",
     "MORAL", "ECONOMIC", "ANTI_AI", "NO"),
    ("Debate thread", "AI art is just a tool.",
     "Right, and a microwave makes you a chef.",
     "ART_VALUE", "NONE", "ANTI_AI", "YES"),
    ("Antis harassing a small creator again", "",
     "Every single time. Zero arguments, all mob.",
     "IDENTITY", "NONE", "PRO_AI", "NO"),
    ("What do you use AI for?", "",
     "I'm a dyslexic writer and I use it to mock up covers before I can afford a designer.",
     "PERSONAL_EXPERIENCE", "ECONOMIC", "PRO_AI", "NO"),
    ("Thoughts on AI in game studios?", "",
     "In five years juniors won't exist. Seniors retire and nobody's left who can actually draw.",
     "FEAR_RISK", "NONE", "ANTI_AI", "NO"),
    ("Speedpaint, 40 hours", "It took me 40 hours to paint this and I'm proud of every stroke.",
     "this", "NON_ARGUMENT", "NONE", "ANTI_AI", "NO"),
    ("Generated this in 10 minutes", "",
     "Six fingers again lmao", "NON_ARGUMENT", "NONE", "NEUTRAL", "NO"),
    ("Indie dev here", "",
     "Studios already cut their concept-art budgets because a generated moodboard costs nothing.",
     "ECONOMIC", "NONE", "ANTI_AI", "NO"),
    ("Is prompting a skill?", "",
     "Painters said photography would kill art in the 1840s, and it didn't.",
     "EVIDENCE", "NONE", "PRO_AI", "NO"),
    ("Data centers and water use", "",
     "Each of these images costs real electricity and cooling water for a picture nobody needed.",
     "OTHER", "NONE", "ANTI_AI", "NO"),
    ("Debate thread", "",
     "Some uses seem fine, like moodboards. Selling it as hand-drawn is lying though.",
     "MORAL", "NONE", "ANTI_AI", "NO"),
    ("Debate thread", "You clearly never picked up a pencil.",
     "And you clearly never read my comment. Try again.",
     "NON_ARGUMENT", "NONE", "NEUTRAL", "NO"),
    ("New image model just dropped", "",
     "Wild how fast this stuff moves. No idea where it ends up honestly.",
     "NON_ARGUMENT", "NONE", "NEUTRAL", "NO"),
]


def _load_extra_examples(path: Path):
    """Real examples from my pilot labels, saved by notebook 02; [] if there are none.

    Pilot items are never part of the gold set, so using them here doesn't inflate the gold kappa.
    """
    if path and Path(path).exists():
        return [tuple(x) for x in json.loads(Path(path).read_text(encoding="utf-8"))]
    return []


def build_system_prompt(extra_examples_path: Path | None = None) -> str:
    defs = "\n".join(f"{k}: {v}" for k, v in DEFINITIONS.items())
    ex_lines = []
    for t, p, c, prim, sec, st, sar in EXAMPLES + _load_extra_examples(extra_examples_path):
        ctx = f'POST TITLE: {t}\nPARENT COMMENT: {p or "(none - top-level comment)"}\n'
        ex_lines.append(f'{ctx}COMMENT: "{c}"\n-> primary_type={prim}, secondary_type={sec}, '
                        f'stance={st}, sarcasm={sar}')
    examples = "\n\n".join(ex_lines)
    return f"""You are a careful research assistant coding Reddit comments for a social computing study.

THE DEBATE: whether generative AI should be used, accepted or regulated in art and creative work
(AI image tools, training on artists' work, copyright, 'is it art', artists' jobs, how the two camps treat each other).

YOUR TASK: for the single comment marked COMMENT, decide
1. primary_type  - the kind of support doing the MOST work in the comment;
2. secondary_type - a second, clearly different argument that could stand on its own, else NONE
   (never the same as primary; never NON_ARGUMENT or OTHER);
3. stance toward AI art;
4. sarcasm - YES if the intended meaning differs from the literal words;
5. confidence in your primary_type and stance.
The post title, post body and parent comment are CONTEXT ONLY: read them first and use them to decode the comment (what it replies to, what "this" or "they" refers to, whether it agrees or mocks), but label only the comment. A post body ending in "…[truncated]" was cut for length.
You are not told which community the comment comes from; do not guess it.

ARGUMENT TYPES
{defs}

TIE-BREAKERS (apply the first that matches)
{TIE_BREAKERS}

STANCE
{STANCE_RULES}

PROCEDURE
Step 1: does the comment give any reason or claim about AI art (explicit or clearly implied)? If not -> NON_ARGUMENT.
Step 2: otherwise, pick the claim that does the most work and code it. Cues are hints, not rules: a keyword alone never decides a code.
Step 3: secondary type, then stance, then sarcasm, then confidence.

EXAMPLES (invented for illustration)
{examples}

Record your answer with the record_label tool. Write the rationale first, in at most 30 words, naming the claim that decided the primary type."""


def label_tool(cfg) -> dict:
    return {
        "name": "record_label",
        "description": "Record the codebook labels for the comment.",
        "input_schema": {
            "type": "object",
            "properties": {
                "rationale": {"type": "string",
                              "description": "At most 30 words: which claim decided the primary type, and why this stance."},
                "primary_type": {"type": "string", "enum": cfg.ARG_TYPES},
                "secondary_type": {"type": "string", "enum": cfg.SECONDARY_TYPES},
                "stance": {"type": "string", "enum": cfg.STANCES},
                "sarcasm": {"type": "string", "enum": cfg.YES_NO},
                "confidence": {"type": "string", "enum": ["LOW", "MEDIUM", "HIGH"]},
            },
            "required": ["rationale", "primary_type", "secondary_type", "stance", "sarcasm", "confidence"],
        },
    }


def format_item(row, cfg) -> str:
    """The user message for one comment: post title, body and parent as context, then the comment."""
    parent = row.get("parent_comment", "") or "(none - this is a top-level comment)"
    from .cleaning import clip
    text = clip(str(row["own_text"]), cfg.MAX_CHARS_FOR_LLM)
    parts = []
    if cfg.SHOW_SUBREDDIT_TO_LLM:
        parts.append(f"SUBREDDIT: r/{row['subreddit']}")
    body = row.get("post_text", "") or "(none - link/image post)"
    parts += [f"POST TITLE: {row.get('post_title', '')}",
              f"POST BODY: {body}",
              f"PARENT COMMENT: {parent}",
              f'COMMENT: "{text}"']
    return "\n".join(parts)
