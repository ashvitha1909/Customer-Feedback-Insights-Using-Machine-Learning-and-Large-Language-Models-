import os
import pandas as pd
from groq import Groq
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

DATA_PATH = "data/processed/reviews_clean.csv"
THEME_PATH = "results/theme_samples.txt"
SUMMARY_PATH = "results/llm_summaries.txt"

df = pd.read_csv(DATA_PATH).head(30)   # Limit to 30 for cost-free use

theme_output = []
summary_output = []

print("Running FREE LLM analysis using Groq...")

for review in tqdm(df["Text"], desc="Processing Reviews"):

    # THEME extraction
    theme_prompt = f"""
    Extract 2-5 key themes from this customer review.

    Review:
    {review}

    Output only themes separated by commas.
    """

    theme_resp = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": theme_prompt}]
    )

    themes = theme_resp.choices[0].message.content
    theme_output.append(f"Review:\n{review}\nThemes: {themes}\n\n")

    # SUMMARY
    summary_prompt = f"""
    Summarize this customer review in 2-3 simple sentences.

    Review:
    {review}
    """

    summary_resp = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": summary_prompt}]
    )

    summary = summary_resp.choices[0].message.content
    summary_output.append(f"Review:\n{review}\nSummary: {summary}\n\n")

# SAVE RESULTS
with open(THEME_PATH, "w", encoding="utf-8") as f:
    f.writelines(theme_output)

with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
    f.writelines(summary_output)

print("Themes saved to:", THEME_PATH)
print("Summaries saved to:", SUMMARY_PATH)
