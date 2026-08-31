"""
CodeAlpha Data Analytics Internship — Task 4: Sentiment Analysis
Dataset: 600 synthetic customer product reviews (Amazon-review style)

What this script does (mirrors the task checklist):
1. Classifies review text as Positive / Negative / Neutral using VADER (lexicon-based NLP)
2. Validates model accuracy against ground-truth labels
3. Extracts top positive/negative keywords via word clouds
4. Analyzes sentiment patterns by product
5. Produces charts + a written summary for business use
"""
import re
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

sns.set_theme(style="whitegrid")
OUT = "outputs"

df = pd.read_csv("customer_reviews.csv")
analyzer = SentimentIntensityAnalyzer()

# ============================================================
# STEP 1: Score each review with VADER's compound score
# ============================================================
def classify(text):
    score = analyzer.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "Positive", score
    elif score <= -0.05:
        return "Negative", score
    else:
        return "Neutral", score

results = df["ReviewText"].apply(classify)
df["PredictedSentiment"] = results.apply(lambda x: x[0])
df["CompoundScore"] = results.apply(lambda x: x[1])

df.to_csv(f"{OUT}/reviews_with_sentiment.csv", index=False)

# ============================================================
# STEP 2: Validate against ground truth
# ============================================================
acc = accuracy_score(df["TrueSentiment"], df["PredictedSentiment"])
report = classification_report(df["TrueSentiment"], df["PredictedSentiment"])
cm = confusion_matrix(df["TrueSentiment"], df["PredictedSentiment"],
                       labels=["Positive", "Neutral", "Negative"])

log = [f"Model accuracy vs ground-truth labels: {acc*100:.1f}%", "", report]

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Positive", "Neutral", "Negative"],
            yticklabels=["Positive", "Neutral", "Negative"], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix (Accuracy: {acc*100:.1f}%)")
plt.tight_layout()
plt.savefig(f"{OUT}/01_confusion_matrix.png", dpi=140)
plt.close()

# ============================================================
# STEP 3: Overall sentiment distribution
# ============================================================
counts = df["PredictedSentiment"].value_counts().reindex(["Positive", "Neutral", "Negative"])
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
colors = {"Positive": "#5CB85C", "Neutral": "#F0AD4E", "Negative": "#D9534F"}
axes[0].bar(counts.index, counts.values, color=[colors[c] for c in counts.index])
axes[0].set_title("Overall Sentiment Distribution")
axes[0].set_ylabel("Number of Reviews")
axes[1].pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90,
            colors=[colors[c] for c in counts.index])
axes[1].set_title("Sentiment Share")
plt.tight_layout()
plt.savefig(f"{OUT}/02_sentiment_distribution.png", dpi=140)
plt.close()

# ============================================================
# STEP 4: Sentiment by product
# ============================================================
by_prod = pd.crosstab(df["Product"], df["PredictedSentiment"], normalize="index") * 100
by_prod = by_prod.reindex(columns=["Positive", "Neutral", "Negative"]).sort_values("Positive")
fig, ax = plt.subplots(figsize=(11, 6))
by_prod.plot(kind="barh", stacked=True, ax=ax,
             color=[colors["Positive"], colors["Neutral"], colors["Negative"]])
ax.set_xlabel("% of Reviews")
ax.set_title("Sentiment Breakdown by Product")
ax.legend(title="Sentiment", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(f"{OUT}/03_sentiment_by_product.png", dpi=140)
plt.close()

# ============================================================
# STEP 5: Word clouds for positive vs negative reviews
# ============================================================
STOP = set("the a an is it this was were and or but for with on in of to i my me very " \
           "so really this that will would could just also its it's".split())

def clean(text):
    text = re.sub(r"[^a-zA-Z\s]", " ", text.lower())
    return " ".join(w for w in text.split() if w not in STOP and len(w) > 2)

pos_text = " ".join(clean(t) for t in df[df["PredictedSentiment"] == "Positive"]["ReviewText"])
neg_text = " ".join(clean(t) for t in df[df["PredictedSentiment"] == "Negative"]["ReviewText"])

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
wc_pos = WordCloud(width=700, height=500, background_color="white", colormap="Greens").generate(pos_text)
wc_neg = WordCloud(width=700, height=500, background_color="white", colormap="Reds").generate(neg_text)
axes[0].imshow(wc_pos, interpolation="bilinear")
axes[0].axis("off")
axes[0].set_title("Positive Review Keywords")
axes[1].imshow(wc_neg, interpolation="bilinear")
axes[1].axis("off")
axes[1].set_title("Negative Review Keywords")
plt.tight_layout()
plt.savefig(f"{OUT}/04_wordclouds.png", dpi=140)
plt.close()

# ============================================================
# STEP 6: Product needing the most attention (highest negative %)
# ============================================================
neg_pct = by_prod["Negative"].sort_values(ascending=False)
log.append(f"\nProduct with highest negative sentiment share: {neg_pct.index[0]} ({neg_pct.iloc[0]:.1f}% negative)")
log.append(f"Product with highest positive sentiment share: {by_prod['Positive'].idxmax()} ({by_prod['Positive'].max():.1f}% positive)")

with open(f"{OUT}/sentiment_findings_log.txt", "w") as f:
    f.write("\n".join(str(x) for x in log))

print("\n".join(str(x) for x in log))
print("\nSentiment analysis complete. Results saved to outputs/")
