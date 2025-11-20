import os, json, random
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import entropy
from scipy.linalg import sqrtm
from nltk.translate.bleu_score import sentence_bleu
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# ========================================
# CONFIG
# ========================================
root = "data/openreview/dpga_offline_full/"
real_path = "data/openreview/train.csv"
output_csv = os.path.join(root, "dpga_eval_results_fixed.csv")

# ========================================
# LOAD MODELS
# ========================================
print("🔹 Loading models ...")
emb_model = SentenceTransformer("all-MiniLM-L6-v2")  # dùng cho FID
cls_tokenizer = AutoTokenizer.from_pretrained("roberta-base")
cls_model = AutoModelForSequenceClassification.from_pretrained(
    "roberta-base", num_labels=12
)
cls_model.eval()

# ========================================
# METRICS
# ========================================
def calculate_fid(a, b):
    """Fréchet Inception Distance với căn ma trận chuẩn"""
    mu1, mu2 = a.mean(axis=0), b.mean(axis=0)
    cov1, cov2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    diff = mu1 - mu2
    covmean = sqrtm(cov1.dot(cov2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = np.sum(diff ** 2) + np.trace(cov1 + cov2 - 2 * covmean)
    return max(0, float(fid))


@torch.no_grad()
def inception_score(texts, batch=16):
    """IS = exp(E_x [ KL(p(y|x) || p(y)) ])"""
    probs_all = []
    for i in range(0, len(texts), batch):
        batch_texts = texts[i : i + batch]
        inputs = cls_tokenizer(batch_texts, return_tensors="pt",
                               padding=True, truncation=True)
        logits = cls_model(**inputs).logits
        probs = torch.nn.functional.softmax(logits, dim=1).cpu().numpy()
        probs_all.append(probs)
    probs_all = np.vstack(probs_all)
    p_y = probs_all.mean(axis=0)
    kl = [entropy(p_yx, p_y) for p_yx in probs_all]
    return float(np.exp(np.mean(kl)))


def self_bleu(texts, sample_size=200):
    """1 - BLEU trung bình (cao = đa dạng hơn)"""
    sample = random.sample(texts, min(sample_size, len(texts)))
    scores = []
    for i, t in enumerate(sample):
        refs = [r.split() for j, r in enumerate(sample) if j != i]
        cand = t.split()
        scores.append(sentence_bleu(refs, cand))
    return 1 - float(np.mean(scores))

# ========================================
# LOAD REAL EMBEDDINGS
# ========================================
print("🔹 Encoding real data ...")
real_df = pd.read_csv(real_path)
real_texts = real_df["text"].dropna().tolist()[:2000]
real_emb = emb_model.encode(real_texts, show_progress_bar=True, batch_size=32)

# ========================================
# EVALUATE EACH GENERATION
# ========================================
results = []
for gen in range(0, 10):
    path = os.path.join(root, f"generation_{gen}.csv")
    if not os.path.exists(path):
        continue

    print(f"\n🧩 Evaluating Generation {gen} ...")
    df = pd.read_csv(path).dropna(subset=["text"])
    texts = df["text"].tolist()[:2000]

    syn_emb = emb_model.encode(texts, show_progress_bar=False, batch_size=32)

    fid = calculate_fid(real_emb, syn_emb)
    iscore = inception_score(texts)
    diversity = self_bleu(texts)

    results.append({
        "generation": gen,
        "fid": fid,
        "inception_score": iscore,
        "diversity_(1-selfbleu)": diversity,
        "num_samples": len(texts),
    })

    print(f"FID={fid:.2f}, IS={iscore:.3f}, Diversity={diversity:.3f}")

# ========================================
# SAVE RESULTS
# ========================================
pd.DataFrame(results).to_csv(output_csv, index=False)
print(f"\n✅ Saved fixed evaluation results to {output_csv}")
