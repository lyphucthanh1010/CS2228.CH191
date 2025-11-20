import pandas as pd

# Đường dẫn file gốc
src_path = "../data/openreview/train.csv"

# Đường dẫn file rút gọn
dst_path = "../data/openreview/new_train.csv"

# Số dòng muốn giữ lại
N = 20

df = pd.read_csv(src_path)
df_small = df.head(N)

df_small.to_csv(dst_path, index=False)
print("Done! Số dòng trong train_small.csv:", len(df_small))
