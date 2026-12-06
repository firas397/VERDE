import pandas as pd

df = pd.read_json("data/raw/router_dataset_openai_gpt-oss-120b.jsonl", lines=True)

print("Shape:", df.shape)
print("\nPrimary domain value counts:")
print(df['primary_domain'].value_counts())

df.to_csv("data/raw/prompts_real.csv", index=False)