import pandas as pd
import numpy as np

RAW_PATH ="data/raw/Reviews.csv"
PROCESSED_PATH = "data/processed/reviews_clean.csv"

print("Loading dataset...")
df = pd.read_csv(RAW_PATH)

df = df[['ProductId','UserId','ProfileName','Score','Time','Summary','Text']]
df.dropna(subset=["Text","Score"], inplace=True)

df.drop_duplicates(subset=["ProductId","UserId","Text"], inplace=True)

df = df[df['Score'] != 3]  # remove neutral
df['sentiment'] = df['Score'].apply(lambda x: 1 if x > 3 else 0)

df['review_len'] = df['Text'].apply(len)

df.to_csv(PROCESSED_PATH, index=False)
print("Saved cleaned data to", PROCESSED_PATH)
