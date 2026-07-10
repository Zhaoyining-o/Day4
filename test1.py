import pandas as pd
import numpy as np

# 1. 读取数据 (使用公共 URL)
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
print(f"原始数据形状: {df.shape}")

# 为了演示重复值处理，我们人为添加几行重复记录
df = pd.concat([df, df.iloc[:5]], ignore_index=True)

# 2. 识别并处理重复记录
duplicates_count = df.duplicated().sum()
print(f"发现重复记录数: {duplicates_count}")
df = df.drop_duplicates(ignore_index=True)

# 3. 缺失值处理
print("\n处理前的缺失值统计:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# 方法 A: 删除缺失值 (Embarked 只有少数缺失，直接删除这些行)
df = df.dropna(subset=['Embarked'])

# 方法 B: 填充缺失值 (Age 缺失较多，使用中位数填充以避免受极端异常值影响)
df['Age'] = df['Age'].fillna(df['Age'].median())

# 方法 C: 插值法 (假设 Fare 有缺失，使用线性插值平滑处理)
df['Fare'] = df['Fare'].interpolate(method='linear')

# 方法 D: 异常值/极端缺失值处理 (Cabin 缺失太多，将其转换为一个特征指示变量)
df['Has_Cabin'] = df['Cabin'].notnull().astype(int)
df = df.drop(columns=['Cabin'])

# 4. 数据类型转换和格式标准化
# 将 'Sex' 和 'Embarked' 转换为分类类型以节省内存并加速后续模型训练
df['Sex'] = df['Sex'].astype('category')
df['Embarked'] = df['Embarked'].astype('category')

# 格式标准化：将姓名转换为纯小写并去除首尾空格
df['Name'] = df['Name'].str.lower().str.strip()

print("\n数据清洗完成后的基本信息:")
print(df.info())