import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import random

# ============================
# Load datasets
# ============================
real_path = "data/openreview/train.csv"
synthetic_path = "data/openreview/dpga_demo_full/synthetic_dpga_elite.csv"

real_df = pd.read_csv(real_path)
syn_df = pd.read_csv(synthetic_path)

print(f"✅ Loaded {len(real_df)} real and {len(syn_df)} synthetic samples")

# ============================
# Show random comparison samples
# ============================
sample_size = min(5, len(syn_df))
pairs = []

for _ in range(sample_size):
    real_row = real_df.sample(1).iloc[0]
    syn_row = syn_df.sample(1).iloc[0]
    pairs.append((real_row["text"], syn_row["text"]))

print("\n🔍 Sample Comparison (Real vs Synthetic):\n")
for i, (r, s) in enumerate(pairs, 1):
    print(f"--- Pair {i} ---")
    print(f"🟢 Real:      {r[:200]}...")
    print(f"🔵 Synthetic: {s[:200]}...\n")

# ============================
# Basic statistics
# ============================
real_len = real_df["text"].apply(lambda x: len(str(x).split()))
syn_len = syn_df["text"].apply(lambda x: len(str(x).split()))

print("📊 --- Basic Text Stats ---")
print(f"Average length (Real):      {real_len.mean():.2f} words")
print(f"Average length (Synthetic): {syn_len.mean():.2f} words")
print(f"Std deviation (Real):       {real_len.std():.2f}")
print(f"Std deviation (Synthetic):  {syn_len.std():.2f}")

# ============================
# Semantic similarity
# ============================
print("\n🔹 Computing semantic similarity...")
model = SentenceTransformer("all-MiniLM-L6-v2")

real_sample = real_df["text"].sample(min(200, len(real_df)), random_state=42).tolist()
syn_sample = syn_df["text"].sample(min(200, len(syn_df)), random_state=42).tolist()

real_emb = model.encode(real_sample, show_progress_bar=False)
syn_emb = model.encode(syn_sample, show_progress_bar=False)

# Pairwise cosine similarity
sim = cosine_similarity(real_emb, syn_emb)
avg_sim = np.mean(sim)
max_sim = np.max(sim)
min_sim = np.min(sim)

print("\n🧠 --- Semantic Similarity ---")
print(f"Average cosine similarity (Real↔Synthetic): {avg_sim:.4f}")
print(f"Highest similarity: {max_sim:.4f}")
print(f"Lowest similarity:  {min_sim:.4f}")
