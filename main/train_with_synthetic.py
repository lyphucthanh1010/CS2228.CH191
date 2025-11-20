import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ============= CONFIG =============
real = "data/openreview/train.csv"
synthetic = "data/openreview/dpga_demo_full/synthetic_dpga_elite.csv"

print("🔹 Loading data...")
real_df = pd.read_csv(real)
syn_df = pd.read_csv(synthetic)

# Gộp label (nếu có 2 cột label1 + label2)
if "label1" in real_df.columns and "label2" in real_df.columns:
    real_df["label"] = real_df["label1"].astype(str) + "_" + real_df["label2"].astype(str)
    syn_df["label"] = syn_df["label1"].astype(str) + "_" + syn_df["label2"].astype(str)

def train_and_eval(df, name):
    X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.2, random_state=42)
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_tfidf, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test_tfidf))
    print(f"✅ {name} accuracy: {acc:.4f}")
    return acc

print("\n🚀 Evaluating models...")
acc_real = train_and_eval(real_df, "Real data")
acc_syn = train_and_eval(syn_df, "Synthetic DPGA")
acc_mix = train_and_eval(pd.concat([real_df, syn_df]), "Hybrid (Real + Synthetic)")

print("\n🎯 Summary:")
print(f"Real: {acc_real:.4f}, Synthetic: {acc_syn:.4f}, Hybrid: {acc_mix:.4f}")
