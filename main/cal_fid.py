import os, random
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
from scipy import linalg
from concurrent.futures import ThreadPoolExecutor, as_completed

# ==============================
# CONFIG
# ==============================
train_csv_path = "data/openreview/train.csv"
result_dir = "data/openreview/dpga_iterations_final/"
os.makedirs(result_dir, exist_ok=True)

iterations = 10           # 🔹 10 vòng đúng như paper
syn_per_iter = 1000
elite_num = 100
epsilon = 4.0
sigma = 1 / epsilon  # 0.125

# ==============================
# MODELS
# ==============================
print("🔹 Loading models...")
text_model = "google/flan-t5-small"  # 🔹 dùng model nhỏ để nhanh hơn
tokenizer = AutoTokenizer.from_pretrained(text_model)
model = AutoModelForSeq2SeqLM.from_pretrained(text_model)
emb_model = SentenceTransformer("all-MiniLM-L6-v2")

# ==============================
# UTILS
# ==============================
def generate_text(prompt):
    """Sinh câu ngắn học thuật"""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, max_new_tokens=60, temperature=0.8, do_sample=True, num_beams=2)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def compute_embeddings(texts):
    emb = emb_model.encode(texts, batch_size=64, show_progress_bar=False)
    emb = emb - emb.mean(axis=0)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return emb

def compute_fid(real_emb, syn_emb):
    mu1, sigma1 = real_emb.mean(axis=0), np.cov(real_emb, rowvar=False)
    mu2, sigma2 = syn_emb.mean(axis=0), np.cov(syn_emb, rowvar=False)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean)
    return float(np.maximum(fid, 0))

# ==============================
# LOAD DATA
# ==============================
df = pd.read_csv(train_csv_path).dropna(subset=["text"])
real_texts = df["text"].astype(str).sample(1000, random_state=42).tolist()
real_emb = compute_embeddings(real_texts)

# ==============================
# EVOLUTION LOOP
# ==============================
records, population_texts = [], real_texts.copy()

for t in range(1, iterations + 1):
    print(f"\n🚀 Iteration {t}/{iterations}")

    # 1️⃣ Chọn elite
    elite_samples = random.sample(population_texts, min(elite_num, len(population_texts)))
    prompts = [f"Viết lại một đoạn đánh giá học thuật tương tự: '{txt[:100]}'." for txt in elite_samples]

    # 2️⃣ Sinh dữ liệu mới
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = [ex.submit(generate_text, p) for p in prompts]
        new_texts = [f.result() for f in tqdm(as_completed(futures), total=len(futures), desc=f"Mutation {t}")]

    # 3️⃣ Cập nhật quần thể
    population_texts = (population_texts + new_texts)[-syn_per_iter:]

    # 4️⃣ Embedding + thêm nhiễu
    syn_emb = compute_embeddings(population_texts)
    noise = np.random.normal(0, sigma, syn_emb.shape)
    syn_emb_dp = syn_emb + noise

    # 5️⃣ Tính FID
    fid = compute_fid(real_emb, syn_emb_dp)
    print(f"📊 FID (iteration {t}): {fid:.4f}")

    records.append({"iteration": t, "fid": fid})

# ==============================
# SAVE METRICS
# ==============================
pd.DataFrame(records).to_csv(os.path.join(result_dir, "metrics.csv"), index=False)
print("\n✅ Done! Saved metrics.csv for FID trend.")
