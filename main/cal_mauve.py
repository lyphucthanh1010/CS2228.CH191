import os, random
import pandas as pd
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
import torch, mauve, matplotlib.pyplot as plt

# ==========================
# CONFIG
# ==========================
train_csv_path = "data/openreview/train.csv"
result_dir = "data/openreview/dpga_mauve/"
os.makedirs(result_dir, exist_ok=True)

iterations = 5
syn_per_iter = 300
elite_num = 100
epsilon = 8.0
sigma = 1 / epsilon

# ==========================
# LOAD MODELS
# ==========================
print("🔹 Loading models...")
text_model = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(text_model)
model = AutoModelForSeq2SeqLM.from_pretrained(text_model)
emb_model = SentenceTransformer("all-MiniLM-L6-v2")

# ==========================
# HELPER FUNCTIONS
# ==========================
def generate_text(text):
    prompt = f"Viết lại một câu nhận xét học thuật theo phong cách sau: '{text[:150]}'. Hãy giữ ngôn ngữ học thuật và không sao chép nguyên văn."
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, max_new_tokens=80, temperature=0.9, do_sample=True)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def compute_embeddings(texts):
    emb = emb_model.encode(texts, batch_size=64, show_progress_bar=False)
    emb = (emb - emb.mean(axis=0)) / emb.std(axis=0)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return emb

# ==========================
# LOAD REAL DATA
# ==========================
real_df = pd.read_csv(train_csv_path).dropna(subset=["text"])
real_texts = real_df["text"].astype(str).sample(500, random_state=42).tolist()
print(f"📘 Loaded {len(real_texts)} real samples.")

# ==========================
# DPGA EVOLUTION + MAUVE
# ==========================
records = []
population = real_texts.copy()

for t in range(1, iterations + 1):
    print(f"\n🚀 Iteration {t}/{iterations}")

    # --- Chọn elite ---
    elite_samples = random.sample(population, min(elite_num, len(population)))

    # --- Mutation / generation ---
    new_texts = []
    for txt in tqdm(elite_samples, desc=f"Mutation {t}", total=len(elite_samples)):
        try:
            new_texts.append(generate_text(txt))
        except Exception as e:
            print(f"⚠️ Generation error: {e}")

    # --- Cập nhật quần thể ---
    population.extend(new_texts)
    population = population[-syn_per_iter:]

    # --- Lưu dữ liệu synthetic ---
    syn_path = os.path.join(result_dir, f"synthetic_iter{t}.csv")
    pd.DataFrame({"text": population}).to_csv(syn_path, index=False)

    # --- Compute MAUVE ---
    syn_texts = random.sample(population, min(300, len(population)))
    result = mauve.compute_mauve(
        p_text=syn_texts,
        q_text=real_texts,
        device_id=0 if torch.cuda.is_available() else -1,
        featurize_model_name="gpt2",
        max_text_length=128,
        verbose=False
    )

    score = result.mauve
    records.append({"iteration": t, "mauve_score": score})
    print(f"✅ Iteration {t}: MAUVE = {score:.4f}")

# ==========================
# SAVE RESULTS
# ==========================
df = pd.DataFrame(records)
out_csv = os.path.join(result_dir, "metrics_mauve.csv")
df.to_csv(out_csv, index=False)
print(f"\n📊 Saved MAUVE metrics → {out_csv}")

# ==========================
# PLOT CURVE
# ==========================
if len(df) > 1:
    plt.figure(figsize=(7,4))
    plt.plot(df["iteration"], df["mauve_score"], marker="o", color="teal", linewidth=2)
    plt.title("MAUVE Score Across DPGA Iterations", fontsize=14)
    plt.xlabel("Iteration")
    plt.ylabel("MAUVE Score")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plot_path = os.path.join(result_dir, "mauve_curve.png")
    plt.savefig(plot_path, dpi=300)
    print(f"📈 Saved plot → {plot_path}")
