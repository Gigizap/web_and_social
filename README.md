# Portugal–Croatia Disallowed-Goal — Reddit Analysis

Reply-network + sentiment/entity analysis of the 2026 World Cup Portugal–Croatia
controversy. Full write-up in `final_report.tex`.

## Install

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Run (in order)

```bash
python reddit_scraper.py       # 1. collect posts + comments      -> data/
python analysis_pipeline.py    # 2. network + sentiment + entities -> output/
python make_report.py          # 3. figures + LaTeX tables         -> figures/, tables/
pdflatex final_report.tex      # 4. build the PDF report
```

## Language audit (optional side experiment, in `language analysis/`)

```bash
python "language analysis/language_split.py"           # posts: English vs mother-tongue
python "language analysis/comments_language_split.py"  # comments: English vs mother-tongue
python "language analysis/make_charts.py"              # charts -> language analysis/out/charts/
```
