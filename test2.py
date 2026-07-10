import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False 

# 自动定位到当前运行脚本的目录下寻找 csv 文件
current_dir = os.path.dirname(__file__)
file_path = os.path.join(current_dir, "pollution.csv")

print(f"正在尝试读取本地文件: {file_path}")

# 1. 读取本地数据
try:
    # 试着自动读取，如果不确定索引列，先不强制 index_col=0
    df_air = pd.read_csv(file_path)
    print("成功读取本地数据！开始兼容性处理...")
except FileNotFoundError:
    print(f"\n❌ 报错了：在文件夹下找不到 pollution.csv 文件！")
    print(f"请确保你把下载好的 csv 文件放到了这个位置: {current_dir}")
    exit()

# 2. 智能化列名清洗（无论什么版本的数据集都能自动匹配）
# 将所有列名变小写，方便统一处理
df_air.columns = df_air.columns.str.lower()

# 统一重命名映射字典（把可能出现的英文名统一换成我们需要的名字）
rename_dict = {
    'pm2.5': 'PM2.5', 'pm25': 'PM2.5',
    'dewp': 'Dew_Point', 'dew_point': 'Dew_Point', 'dew': 'Dew_Point',
    'temp': 'Temperature', 'temperature': 'Temperature',
    'pres': 'Pressure', 'pressure': 'Pressure',
    'iws': 'Wind_Speed', 'wind_speed': 'Wind_Speed', 'wnd_spd': 'Wind_Speed'
}
df_air.rename(columns=rename_dict, inplace=True)

# 如果数据里没有整合的时间索引，我们用自带的 year, month, day, hour 拼一个出来
if 'year' in df_air.columns and 'month' in df_air.columns:
    print("检测到原始多列时间格式，正在自动合并时间轴...")
    df_air['date'] = pd.to_datetime(df_air[['year', 'month', 'day', 'hour']])
    df_air.set_index('date', inplace=True)
elif 'date' in df_air.columns:
    df_air['date'] = pd.to_datetime(df_air['date'])
    df_air.set_index('date', inplace=True)
else:
    # 如果实在找不到时间列，就把第一列作为索引
    df_air.set_index(df_air.columns[0], inplace=True)
    df_air.index = pd.to_datetime(df_air.index)

# 3. 确保核心列存在，处理 PM2.5 的缺失值
if 'PM2.5' in df_air.columns:
    df_air['PM2.5'] = df_air['PM2.5'].interpolate(method='linear')
else:
    print("❌ 错误：数据集中未找到 PM2.5 相关的列，请检查文件内容。")
    exit()

# 4. 计算统计指标与相关性
print("\n污染物的基本统计指标:\n", df_air[['PM2.5']].describe())
available_cols = [c for c in ['PM2.5', 'Dew_Point', 'Temperature', 'Pressure', 'Wind_Speed'] if c in df_air.columns]
corr_matrix = df_air[available_cols].corr()

# 5. 数据可视化
fig = plt.figure(figsize=(16, 12))

# 图表 A：折线图
plt.subplot(2, 2, 1)
plt.plot(df_air.index[:1000], df_air['PM2.5'][:1000], color='crimson', alpha=0.8)
plt.title('PM2.5 浓度时间序列变化 (前1000小时)')
plt.xlabel('时间')
plt.ylabel('PM2.5 (ug/m^3)')

# 图表 B：散点图
plt.subplot(2, 2, 2)
if 'Temperature' in df_air.columns:
    plt.scatter(df_air['Temperature'], df_air['PM2.5'], alpha=0.2, s=10, color='teal')
    plt.title('PM2.5 浓度 vs 温度')
    plt.xlabel('温度 (℃)')
    plt.ylabel('PM2.5 (ug/m^3)')

# 图表 C：热力图
plt.subplot(2, 2, 3)
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('空气质量与气象指标相关性热力图')

# 图表 D：柱状图（季节性分析）
monthly_pm25 = df_air.groupby(df_air.index.month)['PM2.5'].mean()
plt.subplot(2, 2, 4)
sns.barplot(x=monthly_pm25.index, y=monthly_pm25.values, palette="viridis")
plt.title('各月份 PM2.5 平均浓度 (季节性分析)')
plt.xlabel('月份')
plt.ylabel('平均 PM2.5 浓度')

plt.tight_layout()
print("正在生成图表，请稍候...")
plt.show()