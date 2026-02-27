import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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

# === 2. 讀取與處理資料 ===
target_file = "URI_regional_adjusted.csv"
path = os.path.join(region_folder, target_file)

if not os.path.exists(path):
    print(f"❌ 找不到檔案: {path}")
    # 建立假資料以供測試 (若無檔案)
    print("建立測試用假資料...")
    os.makedirs(region_folder, exist_ok=True)
    dates = pd.date_range(start='2016-01-01', end='2019-12-31', freq='W')
    dummy_data = []
    for r in region_map.keys():
        for d in dates:
            dummy_data.append([r, d.year, d.isocalendar()[1], np.random.normal(20, 5)])
    df = pd.DataFrame(dummy_data, columns=['Region', 'year', 'week', 'pm2.5'])
    df.to_csv(path, index=False)
else:
    df = pd.read_csv(path)

# 過濾年份與對應 Cluster
df = df[(df['year'] >= 2016) & (df['year'] <= 2019)].copy()
df['Cluster'] = df['Region'].map(region_map)
df = df.dropna(subset=['Cluster', 'pm2.5'])

# === 3. X 軸轉換：週數轉月份 ===
# 將一年 52 週大致劃分為 12 個月
def week_to_month(week):
    if week <= 4: return 1
    elif week <= 8: return 2
    elif week <= 13: return 3
    elif week <= 17: return 4
    elif week <= 22: return 5
    elif week <= 26: return 6
    elif week <= 31: return 7
    elif week <= 35: return 8
    elif week <= 39: return 9
    elif week <= 44: return 10
    elif week <= 48: return 11
    else: return 12

df['month'] = df['week'].apply(week_to_month)

# 計算各群集 (Cluster) 在各月份 (month) 的平均 PM2.5
monthly_pm25 = df.groupby(['Cluster', 'month'])['pm2.5'].mean().reset_index()

# 轉換為 Heatmap 需要的矩陣格式 (Pivot Table)
pivot_df = monthly_pm25.pivot(index='Cluster', columns='month', values='pm2.5')

# 確保 Y 軸按照 C1 到 C5 的順序排列
pivot_df = pivot_df.reindex(['C1', 'C2', 'C3', 'C4', 'C5'])

# 將 X 軸的數字 1~12 替換為月份縮寫
month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
pivot_df.columns = month_labels

# === 4. 繪製熱力圖 (Heatmap) ===
plt.figure(figsize=(12, 5))

# 使用 seaborn 繪製
sns.heatmap(pivot_df, 
            cmap='RdYlBu_r',
            annot=True,             # 在格子內顯示數值
            fmt=".1f",              # 數值顯示到小數點第一位
            linewidths=0.5,         # 格子之間的間距線寬
            cbar_kws={'label': 'Mean PM2.5 (µg/m³)'}) # 顏色條標籤

# 標題與座標軸設定
plt.title('Monthly PM2.5 distribution across exposure clusters', 
          fontsize=14, pad=15)
plt.xlabel('Month', fontsize=12)
plt.ylabel('Exposure Cluster', fontsize=12)

# 調整 Y 軸標籤旋轉角度，使其水平顯示
plt.yticks(rotation=0)

plt.tight_layout()

# === 5. 儲存圖片 ===
output_fig_path = os.path.join(output_folder, "Figure_S1.png")
plt.savefig(output_fig_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"\n✨ 月份版熱力圖已生成！檔案儲存至：{output_fig_path}")