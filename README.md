# CodeAlpha_SentimentAnalysis

**Task 4 — Sentiment Analysis**
Internship: Data Analytics @ CodeAlpha

## What This Project Does
Classifies 600 customer product reviews as Positive / Negative / Neutral using
VADER (lexicon-based NLP), validates accuracy against ground-truth labels (79.2%),
and identifies which product and keywords are driving negative sentiment.

## How to Run
```bash
pip install pandas vaderSentiment wordcloud scikit-learn matplotlib seaborn
python generate_reviews.py
python sentiment_analysis.py
```
All results are saved to `outputs/`.

## Read the Full Findings
See [`sentiment_report.md`](sentiment_report.md) for the complete write-up, including
an honest note on where the model underperforms (Neutral class) and why.

## Next Steps (per CodeAlpha instructions)
1. Push this folder as a GitHub repo named `CodeAlpha_SentimentAnalysis`
2. Record a short video walking through the findings and word clouds
3. Post the video on LinkedIn tagging @CodeAlpha, with the GitHub link
4. Submit via the internship submission form
