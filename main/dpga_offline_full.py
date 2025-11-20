import os, json, random
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ==============================
# CONFIG
# ==============================
T = 3                       # Số thế hệ tiến hóa
elite_num = 200             # Số mẫu elite mỗi vòng
syn_num = 1000              # Số mẫu synthetic ban đầu
max_workers = 6
epsilon = 6.0               # DP (epsilon càng nhỏ -> riêng tư hơn)
sigma = 1 / epsilon         # Độ lệch chuẩn của nhiễu Gaussian

result_root = "data/openreview/dpga_offline_full/"
os.makedirs(result_root, exist_ok=True)

train_csv = "data/openreview/train.csv"

# ==============================
# LOAD MODELS
# ==============================
print("🔹 Loading models...")
text_model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(text_model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(text_model_name)
emb_model = SentenceTransformer("all-MiniLM-L6-v2")

# ==============================
# HELPER FUNCTIONS
# ==============================
def prompt_from_metadata(label1, label2, text):
    return (
        f"Hãy viết một đoạn đánh giá học thuật thuộc chủ đề '{label1}' và '{label2}'. "
        f"Dựa trên phong cách của câu sau: '{text[:120]}'. "
        f"Giữ đúng chủ đề và không sao chép nguyên văn."
    )

def generate_text(label1, label2, text):
    prompt = prompt_from_metadata(label1, label2, text)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, max_new_tokens=60, temperature=0.8, do_sample=True)
    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

def get_embeddings(texts):
    return emb_model.encode(texts, batch_size=32, show_progress_bar=False)

def add_dp_noise(embeddings):
    noise = np.random.normal(0, sigma, embeddings.shape)
    return embeddings + noise

def select_elite(embeddings, k=elite_num):
    sim = cosine_similarity(embeddings)
    diversity_score = 1 - sim.mean(axis=1)
    elite_idx = np.argsort(diversity_score)[-k:]
    return elite_idx

# ==============================
# MUTATION & CROSSOVER
# ==============================
def mutate_text(t):
    words = t.split()
    if len(words) > 6:
        i = random.randint(0, len(words) - 2)
        words[i], words[i + 1] = words[i + 1], words[i]
    if random.random() < 0.3:
        words.append(random.choice(["hơn", "tốt hơn", "đáng tin cậy", "hiệu quả"]))
    return " ".join(words)

def cross_text(t1, t2):
    w1, w2 = t1.split(), t2.split()
    if len(w1) < 3 or len(w2) < 3:
        return t1
    cut = min(len(w1), len(w2)) // 2
    return " ".join(w1[:cut] + w2[cut:])

def evolve_generation(elite_samples):
    mutated, crossed = [], []
    for e in elite_samples:
        mutated.append({
            "label1": e["label1"],
            "label2": e["label2"],
            "text": mutate_text(e["text"])
        })
    for _ in range(len(elite_samples) // 2):
        a, b = random.sample(elite_samples, 2)
        crossed.append({
            "label1": a["label1"],
            "label2": b["label2"],
            "text": cross_text(a["text"], b["text"])
        })
    return elite_samples + mutated + crossed

# ==============================
# DPGA PIPELINE
# ==============================
def dpga_pipeline():
    df = pd.read_csv(train_csv)
    df["label"] = df["label1"].astype(str) + "_" + df["label2"].astype(str)
    print(f"📘 Loaded dataset: {len(df)} samples")

    # === Initial Population ===
    print("\n🚀 Initial Generation (G0)")
    init_samples = []
    for _, row in tqdm(df.sample(n=min(len(df), syn_num)).iterrows(), total=syn_num):
        text = generate_text(row["label1"], row["label2"], row["text"])
        init_samples.append({"label1": row["label1"], "label2": row["label2"], "text": text})
    population = init_samples
    pd.DataFrame(population).to_csv(f"{result_root}/generation_0.csv", index=False)

    # === Evolution Loop ===
    for gen in range(1, T + 1):
        print(f"\n🧬 Generation {gen}")

        texts = [p["text"] for p in population]
        emb = add_dp_noise(get_embeddings(texts))
        elite_idx = select_elite(emb)
        elite = [population[i] for i in elite_idx]
        pd.DataFrame(elite).to_csv(f"{result_root}/elite_gen_{gen}.csv", index=False)
        print(f"✅ Saved elite set ({len(elite)} samples)")

        # Mutation + Crossover -> Next Generation
        population = evolve_generation(elite)
        pd.DataFrame(population).to_csv(f"{result_root}/generation_{gen}.csv", index=False)
        print(f"✅ Saved generation {gen}: {len(population)} samples")

    print("\n🎯 DPGA-Offline synthetic data generation complete!")
    print(f"📂 Output folder: {result_root}")

if __name__ == "__main__":
    dpga_pipeline()
