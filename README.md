# Like-Minded vs. Mixed Communities: An LLM-Assisted Analysis of AI-Art Discourse on Reddit

CMPT 868 term project

This project compares how people argue about AI art in three subreddits: r/DefendingAIArt (pro-AI),
r/ArtistHate (anti-AI) and r/aiwars (a debate space for both sides). Claude Haiku 5.5 labels 4,115
comments with an argument type and a stance, after I validated it against 240 comments I labelled by
hand. The notebooks then answer the four research questions in the paper.

## Files submitted

```
README.md               this file
requirements.txt        Python packages needed
config.py               all settings: subreddits, dates, sample sizes, model, seed (868)
notebooks/
  01_collect_and_prepare.ipynb   download, clean and sample comments; create the labelling sheets
  02_pilot_and_prompt.ipynb      label the 30 pilot comments with Claude, compare, freeze the prompt
  03_validate_on_gold.ipynb      compare Claude with my 240 gold labels (RQ3)
  04_label_full_dataset.ipynb    label all 4,115 comments with Claude
  05_analysis.ipynb              all statistics and figures for RQ1-RQ4
src/                    code the notebooks use (data access, cleaning, prompt, labelling, statistics, plots)
data/
  raw/                  downloaded comments
  processed/            cleaned and labelled datasets (notebook 05 runs on these)
  labeling/             my pilot labels, gold labels and disagreement review
  llm/                  the frozen prompt and every answer Claude returned
outputs/
  tables/               result tables (CSV)
  figures/              result figures (PNG)
  key_results.txt       the main numbers written as sentences
```

## Environment

1. Install Python 3.10 or newer.
2. Open a terminal in this folder and run:
   ```
   pip install -r requirements.txt
   ```

## Reproduce the results (about 2 minutes, no API key needed)

All labelled data is included, so the analysis can be rerun without calling Claude.

1. Start Jupyter in this folder:
   ```
   jupyter notebook
   ```
2. Open `notebooks/05_analysis.ipynb` and choose **Kernel -> Restart & Run All**.
3. The tables, figures and `outputs/key_results.txt` are recreated.

## If you want to run the full pipeline from scratch

This downloads new data and calls the Claude API, so it needs an Anthropic API key and costs API
credit. Create a file named `.env` in this folder containing `ANTHROPIC_API_KEY=your-key`. Then run
the notebooks in order with **Kernel -> Restart & Run All**:

| Step | What to do |
|---|---|
| 1 | Run notebook 01 (downloads from the Arctic Shift archive; 20-60 minutes) |
| 2 | Label `data/labeling/pilot_to_label.xlsx` by hand (30 comments) |
| 3 | Run notebook 02 |
| 4 | Label `data/labeling/gold_to_label.xlsx` by hand (240 comments) |
| 5 | Run notebook 03, then fill in `error_cause` in `gold_disagreements_to_review.xlsx` |
| 6 | Run notebook 04 (labels all comments with Claude; 15-40 minutes) |
| 7 | Run notebook 05 |

Finished work is saved as it goes, so an interrupted download or labelling run continues where it
stopped, and spreadsheets that are already filled in are never overwritten.


## Notes
- The comments come from the public Arctic Shift archive of Reddit. Usernames were replaced with
  salted hashes, and the data is included only so the results can be checked. Please do not
  redistribute.