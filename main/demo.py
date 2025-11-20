from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch, json

# ✅ Load model đã fine-tune
model_path = "/home/ptlydigiai/DPGA-TextSyn/downstream/text_classification/model/openreview/checkpoint-1052"
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)

# ✅ Load class mapping nếu có
try:
    with open("./data/openreview/class.json") as f:
        class_map = json.load(f)
except:
    class_map = {str(i): f"Class {i}" for i in range(model.config.num_labels)}

# ✅ Các ví dụ để demo
examples = [
    "A graph neural network is used to improve node classification tasks."
]

print("\n🎯 OpenReview Text Classification Demo\n")
for text in examples:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        logits = model(**inputs).logits
        pred_id = torch.argmax(logits, dim=-1).item()
        label = class_map.get(str(pred_id), f"Class {pred_id}")
    print(f"📝 Input: {text}")
    print(f"🔍 Predicted Label: {label}\n")
