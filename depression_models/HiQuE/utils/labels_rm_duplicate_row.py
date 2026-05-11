import pandas as pd
import os

# 读取CSV文件
file_path = '../labels/metadata.csv'
df = pd.read_csv(file_path)

# 显示原始数据信息
print("原始数据信息:")
print(f"总行数: {len(df)}")

# 删除重复行（默认保留第一次出现的行）
df_cleaned = df.drop_duplicates()

# 显示清理后的数据信息
print(f"\n清理后数据信息:")
print(f"总行数: {len(df_cleaned)}")

# 保存清理后的数据到新文件
output_path = '../labels/metadata_cleaned.csv'
df_cleaned.to_csv(output_path, index=False)
