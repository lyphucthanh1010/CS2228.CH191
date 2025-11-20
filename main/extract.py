import json
import pandas as pd

def extract_keys_to_csv(json_data, out_path="metrics_fields.csv"):
    """
    Đọc dữ liệu JSON kết quả test, lọc danh sách các keys (tên trường)
    và lưu ra file CSV (chỉ gồm cột tên field, không có giá trị).
    """
    # Nếu json_data là chuỗi JSON, parse nó
    if isinstance(json_data, str):
        data = json.loads(json_data)
    else:
        data = json_data

    # Lấy danh sách keys
    keys = list(data.keys())

    # Tạo DataFrame
    df = pd.DataFrame({"Field": keys})

    # Xuất ra CSV
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"✅ Exported {len(keys)} fields to '{out_path}'")


# ==== DEMO ====
json_str = """{
    "epoch": 5.0,
    "test_accuracy_all": 0.42973552942276,
    "test_accuracy_class_1": 0.5,
    "test_accuracy_class_10": 0.6209677419354839,
    "test_accuracy_class_11": 0.5347222222222222,
    "test_accuracy_class_12": 0.5851851851851851,
    "test_accuracy_class_2": 0.6943793911007026,
    "test_accuracy_class_3": 0.23728813559322035,
    "test_accuracy_class_4": 0.6722689075630253,
    "test_accuracy_class_5": 0.7831325301204819,
    "test_accuracy_class_6": 0.42592592592592593,
    "test_accuracy_class_7": 0.5416666666666666,
    "test_accuracy_class_8": 0.5308641975308642,
    "test_accuracy_class_9": 0.8691860465116279,
    "test_confusion_matrix": "[[190,119,9,15,10,3,2,2,5,11,0,14], ...]",
    "test_inception_score": 4.430788040161133,
    "test_loss": 1.210092544555664,
    "test_runtime": 6495.6405,
    "test_samples_per_second": 0.431,
    "test_steps_per_second": 0.014
}"""

extract_keys_to_csv(json_str)
