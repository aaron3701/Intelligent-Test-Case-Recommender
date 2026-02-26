# src/preprocessing/preprocess.py

import pandas as pd
from sentence_transformers import SentenceTransformer

print("Loading historical data...")
raw = pd.read_csv("C:/Users/mkchern/Documents/Python Projects/Intelligent Test Case Recommender/data/raw/historical.csv")


# =========================
# 1. Priority → numeric
# =========================
priority_map = {
    "00- ultra critical": 6,
    "0- critical": 5,
    "1- high": 4,
    "2-medium": 3,
    "3-low": 2,
    "4-trivial": 1,
    "5-unimportant": 0
}

raw['priority_num'] = raw['Priority'].map(priority_map).fillna(0)


# =========================
# 2. Module / Feature encoding
# =========================
raw['module_num'] = raw['Feature'].astype(str).astype('category').cat.codes


# =========================
# 3. Target label (importance)
# =========================
# high risk → important
raw['importance'] = raw['Case Risk'].apply(lambda x: 1 if x >= 7 else 0)


# =========================
# 4. Title embeddings
# =========================
print("Generating embeddings (this may take time first run)...")

model = SentenceTransformer('all-MiniLM-L6-v2')

titles = raw['Title'].astype(str).tolist()

embeddings = model.encode(
    titles,
    show_progress_bar=True,
    batch_size=64
)

emb_df = pd.DataFrame(
    embeddings,
    columns=[f'emb_{i}' for i in range(embeddings.shape[1])]
)


# =========================
# 5. Combine features
# =========================
numeric_features = raw[['priority_num', 'module_num']].reset_index(drop=True)

features = pd.concat([numeric_features, emb_df], axis=1)

target = raw['importance']


# =========================
# 6. Save for training
# =========================
features.to_csv("data/features/features.csv", index=False)
target.to_csv("data/features/targets.csv", index=False)

print("✅ Preprocessing complete!")
print("Features shape:", features.shape)
print("Target shape:", target.shape)