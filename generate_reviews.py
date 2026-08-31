"""
Generates a synthetic but realistic customer review dataset (Amazon-style),
with a ground-truth sentiment label so we can later validate the model's accuracy.
"""
import random
import pandas as pd

random.seed(7)

products = ["Wireless Earbuds", "Smartwatch", "Blender", "Running Shoes", "Backpack",
            "Bluetooth Speaker", "Face Cream", "Yoga Mat", "Laptop Stand", "Air Fryer"]

positive_templates = [
    "Absolutely love this {p}! Works perfectly and the quality is amazing.",
    "Best {p} I've ever bought, exceeded my expectations completely.",
    "Great value for money, this {p} is fantastic and delivery was fast.",
    "I'm so happy with this {p}, it works exactly as described.",
    "Excellent build quality, the {p} feels premium and durable.",
    "This {p} is a game changer, highly recommend to everyone!",
    "Superb {p}, easy to use and looks great too.",
    "Very satisfied with the {p}, will definitely buy again.",
    "The {p} arrived on time and works flawlessly, five stars!",
    "Impressed by how well this {p} performs, worth every rupee.",
]
negative_templates = [
    "Terrible {p}, stopped working within a week. Total waste of money.",
    "Very disappointed with this {p}, quality is really poor.",
    "The {p} broke on the second day, worst purchase ever.",
    "Do not buy this {p}, it's cheaply made and unreliable.",
    "Awful experience, the {p} doesn't work as advertised at all.",
    "This {p} is a scam, completely useless and overpriced.",
    "Regret buying this {p}, customer service was unhelpful too.",
    "Poor quality {p}, arrived damaged and looks nothing like the photos.",
    "Waste of money, this {p} is uncomfortable and badly designed.",
    "Extremely unhappy with the {p}, requesting a refund immediately.",
]
neutral_templates = [
    "The {p} is okay, does the job but nothing special.",
    "Average {p}, works fine for basic use but not impressive.",
    "It's an alright {p}, packaging was decent, delivery was on time.",
    "The {p} is as expected, nothing extra to mention.",
    "Decent {p} for the price, could be better in some areas.",
    "This {p} works, though I expected slightly better quality.",
    "Received the {p} on time, still testing it out.",
    "The {p} is fine, matches the description given on the listing.",
]

rows = []
for i in range(600):
    label = random.choices(["Positive", "Negative", "Neutral"], weights=[0.45, 0.30, 0.25])[0]
    product = random.choice(products)
    if label == "Positive":
        text = random.choice(positive_templates).format(p=product)
    elif label == "Negative":
        text = random.choice(negative_templates).format(p=product)
    else:
        text = random.choice(neutral_templates).format(p=product)

    # small realistic noise: occasional extra clause
    if random.random() < 0.25:
        extra = random.choice([
            " Shipping took a bit long though.",
            " Packaging was nice.",
            " Would consider other brands next time.",
            " My friend also bought one.",
            " Using it for a month now.",
        ])
        text += extra

    rows.append({
        "ReviewID": f"REV{1000+i}",
        "Product": product,
        "ReviewText": text,
        "TrueSentiment": label,
    })

df = pd.DataFrame(rows)
df.to_csv("customer_reviews.csv", index=False)
print(f"Generated {len(df)} reviews -> customer_reviews.csv")
print(df["TrueSentiment"].value_counts())
