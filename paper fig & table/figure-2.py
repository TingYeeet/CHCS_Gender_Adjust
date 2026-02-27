import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# === 1. 設定路徑與初始化 ===
region_folder = "../3-2_gender_adjust+pm25_region"
output_folder = "./output/"
os.makedirs(output_folder, exist_ok=True)

# 設定字體
plt.rcParams['font.sans-serif'] = ['Arial', 'Microsoft JhengHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# 區域映射
region_map = {
    '高屏': 'C1', '雲嘉南': 'C2', '苗中彰投': 'C3', '北北基桃竹': 'C4', '宜花東': 'C5'
}

# 配色方案
CLUSTER_COLORS = {
    'C1': '#D62728', 'C2': '#BCBD22', 'C3': '#FF7F0E', 'C4': '#2CA02C', 'C5': '#1F77B4'
}

# === 2. 讀取與處理資料 ===
target_file = "URI_regional_adjusted.csv"
path = os.path.join(region_folder, target_file)

if not os.path.exists(path):
    print(f"❌ 找不到檔案: {path}")
    exit()

df = pd.read_csv(path)
df = df[(df['year'] >= 2016) & (df['year'] <= 2019)].copy()
df['Cluster'] = df['Region'].map(region_map)
df = df.dropna(subset=['Cluster', 'pm2.5'])

# 計算週平均
weekly_pm25 = df.groupby(['Cluster', 'week'])['pm2.5'].mean().reset_index()

# === 3. 繪製折線圖 ===
fig, ax = plt.subplots(figsize=(10, 6))

clusters = ['C1', 'C2', 'C3', 'C4', 'C5']
cluster_labels = {'C1': 'C1', 'C2': 'C2', 'C3': 'C3', 'C4': 'C4', 'C5': 'C5'}

for c in clusters:
    subset = weekly_pm25[weekly_pm25['Cluster'] == c]
    ax.plot(subset['week'], subset['pm2.5'], 
            label=cluster_labels[c], 
            color=CLUSTER_COLORS[c], 
            linewidth=2, 
            marker=None, 
            alpha=0.9)

# === 4. X 軸轉換：週數轉月份 ===
# 定義每個月大約起始的週數
month_weeks = [1, 5, 9, 14, 18, 23, 27, 32, 36, 40, 45, 49]
month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

ax.set_xticks(month_weeks)
ax.set_xticklabels(month_labels)

# === 5. 圖表樣式調整 ===
ax.grid(False) # 移除網格
ax.set_title('Seasonal variation of weekly PM2.5 concentrations', 
             fontsize=14, pad=35, loc='center')

# 橫向圖例
ax.legend(loc='upper center', 
          bbox_to_anchor=(0.5, 1.08), 
          ncol=5, 
          frameon=False, 
          fontsize=10)

ax.set_xlabel('Month', fontsize=11)
ax.set_ylabel('Mean PM2.5 (µg/m³)', fontsize=11)
ax.set_xlim(1, 52)

# 移除上方與右方邊框
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# 儲存圖片
output_fig_path = os.path.join(output_folder, "Figure2.png")
plt.savefig(output_fig_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"\n✨ 月份版折線圖已生成！檔案儲存至：{output_fig_path}")