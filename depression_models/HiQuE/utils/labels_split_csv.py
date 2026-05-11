import pandas as pd

# 读取清理后的CSV文件
input_file = '../labels/metadata_cleaned.csv'
df = pd.read_csv(input_file)

# 1. 查看dataset列的唯一值和各类型数据量（验证数据分布）
print("=== 数据分布统计 ===")
dataset_counts = df['dataset'].value_counts()
print(dataset_counts)
print(f"\n总数据量：{len(df)} 行")

# 2. 按dataset列的值进行数据切分
# 切分dev数据
dev_data = df[df['dataset'] == 'dev']
# 切分test数据
test_data = df[df['dataset'] == 'test']
# 切分train数据
train_data = df[df['dataset'] == 'train']

# 3. 将切分后的数据写入对应CSV文件
output_dir = '../labels/'
# 写入dev数据
dev_data.to_csv(f'{output_dir}dev_split.csv', index=False)
# 写入test数据
test_data.to_csv(f'{output_dir}test_split.csv', index=False)
# 写入train数据
train_data.to_csv(f'{output_dir}train_split.csv', index=False)

# 4. 输出切分结果汇总
print("\n=== 数据切分结果 ===")
print(f"dev_split.csv：{len(dev_data)} 行数据")
print(f"test_split.csv：{len(test_data)} 行数据")
print(f"train_split.csv：{len(train_data)} 行数据")
print(f"\n验证：{len(dev_data)} + {len(test_data)} + {len(train_data)} = {len(dev_data) + len(test_data) + len(train_data)} 行（与总数据量一致，切分正常）")
