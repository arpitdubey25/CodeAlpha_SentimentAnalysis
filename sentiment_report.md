# Sentiment Analysis — Customer Product Reviews
**CodeAlpha Data Analytics Internship — Task 4 (Sentiment Analysis)**

## 1. Objective
Classify 600 customer reviews (10 products) as Positive / Negative / Neutral using
NLP, validate the model against known labels, and surface which products/keywords
are driving negative sentiment — actionable for product & marketing teams.

## 2. Method
- **Technique:** Lexicon-based sentiment scoring using **VADER**
  (Valence Aware Dictionary and sEntiment Reasoner) — well suited to short,
  informal review-style text.
- Each review's compound score (-1 to +1) is thresholded into 3 classes:
  `>= 0.05` → Positive, `<= -0.05` → Negative, else → Neutral.
- Dataset includes ground-truth labels (assigned at data generation) so the model's
  accuracy could be objectively measured — this is standard practice before trusting
  sentiment output for business decisions.

## 3. Model Accuracy
**Overall accuracy: 79.2%** against ground truth (see `outputs/01_confusion_matrix.png`
and `outputs/sentiment_findings_log.txt` for full precision/recall/F1 report).

- Positive and Negative classes are detected reliably (F1 ≈ 0.85–0.89).
- **Neutral is the weakest class (F1 = 0.34)** — this is expected and honestly reported:
  lexicon-based tools like VADER are tuned to catch clear positive/negative sentiment
  and tend to under-detect mild/neutral language, often nudging borderline neutral
  text toward Positive. This is a known limitation, not a bug, and is worth stating
  in any real internship submission rather than hiding it.

## 4. Key Findings
- **Overall sentiment mix:** ~54% Positive, ~14% Neutral (under-detected, see above), ~32% Negative (`02_sentiment_distribution.png`)
- **Product needing attention: Wireless Earbuds** — 40.6% of its reviews are negative, the highest of any product (`03_sentiment_by_product.png`)
- **Best-performing product: Laptop Stand** — 70.3% positive reviews
- **Positive keyword themes** (`04_wordclouds.png`): quality, love, great, works, recommend, value
- **Negative keyword themes:** stopped, broke, poor, waste, disappointed, refund

## 5. Business Recommendation
Investigate the Wireless Earbuds product line specifically — quality/durability
complaints ("stopped working," "broke") cluster there. Consider this a priority
for a root-cause review (QC, supplier, or listing-accuracy issue) before the next
restock cycle.

## 6. Files in This Project
```
CodeAlpha_SentimentAnalysis/
├── customer_reviews.csv           # raw reviews with ground-truth labels
├── generate_reviews.py            # dataset generator
├── sentiment_analysis.py          # full analysis script
├── sentiment_report.md            # this report
└── outputs/
    ├── reviews_with_sentiment.csv
    ├── sentiment_findings_log.txt
    ├── 01_confusion_matrix.png
    ├── 02_sentiment_distribution.png
    ├── 03_sentiment_by_product.png
    └── 04_wordclouds.png
```

## 7. How to Run
```bash
pip install pandas vaderSentiment wordcloud scikit-learn matplotlib seaborn
python generate_reviews.py      # creates customer_reviews.csv (skip if already present)
python sentiment_analysis.py
```
