import os, json, random
import pandas as pd
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ==============================
# CONFIG
# ==============================
elite_num = 100                # số mẫu elite chọn
syn_num = 300                  # số mẫu synthetic cần sinh
max_workers = 4
epsilon = 4.0                  # mức DP: càng nhỏ càng riêng tư
sigma = 1 / epsilon            # độ lệch chuẩn của nhiễu

result_path = "data/openreview/dpga_demo_full/"
train_csv_path = "data/openreview/train.csv"
subcategory_path = "data/openreview/subcategory.json"
class_path = "data/openreview/class_list.json"

os.makedirs(result_path, exist_ok=True)

# ==============================
# LOAD DATA
# ==============================
df = pd.read_csv(train_csv_path)
with open(subcategory_path, "r", encoding="utf-8") as f:
    subcategory = json.load(f)
with open(class_path, "r", encoding="utf-8") as f:
    class_list = json.load(f)

# ==============================
# LOAD LOCAL MODEL
# ==============================
print("🔹 Loading models...")
text_model_name = "google/flan-t5-base"  # hoặc "t5-small"
tokenizer = AutoTokenizer.from_pretrained(text_model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(text_model_name)
emb_model = SentenceTransformer("all-MiniLM-L6-v2")

# ==============================
# STEP 1 – GENERATE SYNTHETIC TEXT
# ==============================
def prompt_from_metadata(label1, label2, text_example):
    return (
        f"Viết lại một câu đánh giá khoa học về chủ đề '{label1}' – '{label2}', "
        f"giống phong cách sau: '{text_example[:120]}'. "
        f"Hãy giữ nội dung tự nhiên và không sao chép nguyên văn."
    )

def generate_text(label1, label2, text_example):
    prompt = prompt_from_metadata(label1, label2, text_example)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, max_new_tokens=60, temperature=0.8, do_sample=True)
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return {"label1": label1, "label2": label2, "text": text.strip()}

def run_generation():
    examples = df.sample(n=min(len(df), syn_num))
    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for _, row in examples.iterrows():
            futures.append(executor.submit(generate_text, row["label1"], row["label2"], row["text"]))
        for future in tqdm(as_completed(futures), total=len(futures), desc="Generating synthetic"):
            results.append(future.result())
    out_csv = os.path.join(result_path, "synthetic_raw.csv")
    pd.DataFrame(results).to_csv(out_csv, index=False)
    print(f"✅ Synthetic raw data saved: {out_csv}")
    return results

# ==============================
# STEP 2 – COMPUTE EMBEDDINGS + ADD NOISE (DP)
# ==============================
def compute_embeddings(texts):
    print("🔹 Computing embeddings (SentenceTransformer)...")
    emb = emb_model.encode(texts, show_progress_bar=True, batch_size=32)
    return emb

def add_dp_noise(embeddings):
    print("🔹 Adding differential privacy noise...")
    noise = np.random.normal(0, sigma, embeddings.shape)
    return embeddings + noise

# ==============================
# STEP 3 – ELITE SELECTION
# ==============================
def select_elite(embeddings, k=elite_num):
    print("🔹 Selecting elite samples...")
    sim = cosine_similarity(embeddings, embeddings)
    diversity_score = 1 - sim.mean(axis=1)
    elite_idx = np.argsort(diversity_score)[-k:]
    return elite_idx

# ==============================
# STEP 4 – PIPELINE
# ==============================
def dpga_pipeline():
    print("\n🚀 Running DPGA-lite pipeline...\n")

    # (1) Generate synthetic
    results = run_generation()
    texts = [r["text"] for r in results]

    # (2) Compute embeddings & add noise
    emb = compute_embeddings(texts)
    emb_dp = add_dp_noise(emb)
    np.save(os.path.join(result_path, "synthetic_embeddings_dp.npy"), emb_dp)

    # (3) Select elite samples
    elite_idx = select_elite(emb_dp)
    elite_samples = [results[i] for i in elite_idx]

    # (4) Save results
    out_csv = os.path.join(result_path, "synthetic_dpga_elite.csv")
    pd.DataFrame(elite_samples).to_csv(out_csv, index=False)
    print(f"✅ DPGA-lite synthetic data saved: {out_csv}")
    print(f"🧩 Total elite samples: {len(elite_samples)} / {len(results)}")

if __name__ == "__main__":
    dpga_pipeline()
