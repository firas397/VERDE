import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(__file__))
from domain_mapping import map_domain

df = pd.read_csv("data/raw/prompts_real.csv")

# Mapping domain
df['domain'] = df['primary_domain'].apply(map_domain)
df['domain'] = df['domain'].replace('summarization', 'writing')

# Mapping complexity
def map_complexity(score):
    if score <= 2: return "low"
    elif score == 3: return "medium"
    else: return "high"

df['complexity'] = df['complexity_score'].apply(map_complexity)

# Mapping reasoning_need
def map_reasoning_need(row):
    if not row['requires_reasoning']:
        return "low" if row['complexity_score'] <= 2 else "medium"
    else:
        return "high" if row['complexity_score'] >= 4 else "medium"

df['reasoning_need'] = df.apply(map_reasoning_need, axis=1)

# Affichage des distributions
print("Domain:\n", df['domain'].value_counts())
print("\nComplexity:\n", df['complexity'].value_counts())
print("\nReasoning need:\n", df['reasoning_need'].value_counts())

# Sauvegarder uniquement les colonnes utiles
final_df = df[['prompt', 'domain', 'complexity', 'reasoning_need']]
final_df.to_csv("data/processed/prompts_final.csv", index=False)
print("\nSauvegardé:", final_df.shape)