import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from scipy.linalg import sqrtm
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

# ==============================
# CONFIG
# ==============================
real_csv = "data/openreview/train.csv"
synthetic_csv = "data/openreview/dpga_offline_full/generation_3.csv"
model_name = "all-MiniLM-L6-v2"  # dùng cho FID
score_model = "distilbert-base-uncased-finetuned-sst-2-english"  # dùng cho Inception Score

# ==============================
# FID CALCULATION
# ==============================
def calculate_fid(real_emb, syn_emb):
    mu1, sigma1 = real_emb.mean(axis=0), np.cov(real_emb, rowvar=False)
    mu2, sigma2 = syn_emb.mean(axis=0), np.cov(syn_emb, rowvar=False)
    ssdiff = np.sum((mu1 - mu2) ** 2.0)
    covmean = sqrtm(sigma1.dot(sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return fid

# ==============================
# INCEPTION SCORE
# ==============================
def calculate_inception_score(texts, model, tokenizer, splits=5):
    preds = []
    for t in texts:
        inputs = tokenizer(t, return_tensors="pt", truncation=True, padding=True)
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=-1).detach().numpy()[0]
        preds.append(probs)

    preds = np.array(preds)
    scores = []
    split_size = len(preds) // splits
    for i in range(splits):
        part = preds[i * split_size: (i + 1) * split_size]
        py = np.mean(part, axis=0)
        kl = part * (np.log(part + 1e-10) - np.log(py + 1e-10))
        kl_sum = np.mean(np.sum(kl, axis=1))
        scores.append(np.exp(kl_sum))
    return np.mean(scores), np.std(scores)

# ==============================
# MAIN
# ==============================
print("🔹 Loading datasets...")
real_df = pd.read_csv(real_csv)
syn_df = pd.read_csv(synthetic_csv)

real_texts = real_df["text"].astype(str).tolist()[:500]
syn_texts = syn_df["text"].astype(str).tolist()[:500]

print("🔹 Encoding embeddings (for FID)...")
emb_model = SentenceTransformer(model_name)
real_emb = emb_model.encode(real_texts, show_progress_bar=True)
syn_emb = emb_model.encode(syn_texts, show_progress_bar=True)

fid_score = calculate_fid(real_emb, syn_emb)
print(f"✅ FID Score: {fid_score:.4f}")

print("🔹 Calculating Inception Score (semantic diversity)...")
inc_model = AutoModelForSequenceClassification.from_pretrained(score_model)
inc_tokenizer = AutoTokenizer.from_pretrained(score_model)
is_mean, is_std = calculate_inception_score(syn_texts, inc_model, inc_tokenizer)
print(f"✅ Inception Score: {is_mean:.4f} ± {is_std:.4f}")

print("\n🎯 Evaluation Complete!")
