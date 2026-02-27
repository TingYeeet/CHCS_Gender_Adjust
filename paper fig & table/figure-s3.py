import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
import warnings

warnings.filterwarnings('ignore')

# === 參數設定 ===
data_path = "../3-2_gender_adjust+pm25_region"
output_path = "./output/"
os.makedirs(output_path, exist_ok=True)

# 疾病映射 (與 CSV 檔名對應)
TARGET_DISEASES = {
    'Acute sinusitis': '急性Rhinosinusitis_regional_adjusted.csv',
    'Allergic rhinitis': 'Allergicrhinitis_regional_adjusted.csv',
    'Upper respiratory infection (URI)': 'URI_regional_adjusted.csv',
    'Influenza': 'Influenza_regional_adjusted.csv'
}

def get_adjusted_r2(y_true, y_pred, n, k):
    """計算 Adjusted R²"""
    r2 = r2_score(y_true, y_pred)
    return 1 - (1 - r2) * (n - 1) / (n - k - 1)

def analyze_r2_stats(df, outcome_name):
    """提取線性與三次回歸的 Adjusted R²"""
    df.columns = [c.lower() for c in df.columns]
    x = df['pm2.5'].values
    y = df['sex_corrected_incidence'].values
    
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = len(x)
    
    if n < 10: return None

    # 1. 線性回歸 (Linear)
    lin_coeffs = np.polyfit(x, y, 1)
    y_pred_lin = np.poly1d(lin_coeffs)(x)
    adj_r2_lin = get_adjusted_r2(y, y_pred_lin, n, k=1)

    # 2. 三次回歸 (Cubic)
    cub_coeffs = np.polyfit(x, y, 3)
    y_pred_cub = np.poly1d(cub_coeffs)(x)
    adj_r2_cub = get_adjusted_r2(y, y_pred_cub, n, k=3)

    return {
        'Disease': outcome_name,
        'Linear Adjusted R²': adj_r2_lin,
        'Cubic Adjusted R²': adj_r2_cub
    }

# === 執行分析 ===
results = []
for outcome, filename in TARGET_DISEASES.items():
    file_path = os.path.join(data_path, filename)
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        res = analyze_r2_stats(df, outcome)
        if res: results.append(res)
    else:
        print(f"⚠️ 找不到檔案: {file_path}")

if not results:
    print("❌ 沒有分析任何資料，程式結束。")
    exit()

df_plot = pd.DataFrame(results)

# === 繪製長條圖 (Grouped Bar Plot) ===
# 確保圖表按照指定順序顯示
order = ["Acute sinusitis", "Allergic rhinitis", "Upper respiratory infection (URI)", "Influenza"]
df_plot['sort'] = df_plot['Disease'].map({name: i for i, name in enumerate(order)})
df_plot = df_plot.sort_values('sort').drop('sort', axis=1)

# 設定長條圖的 X 軸與寬度
x_indices = np.arange(len(df_plot['Disease']))
width = 0.35  

fig, ax = plt.subplots(figsize=(10, 6))

# 畫兩組長條圖
rects1 = ax.bar(x_indices - width/2, df_plot['Linear Adjusted R²'], width, 
                label='Linear Model', color='#8DA0CB', linewidth=0.5)
rects2 = ax.bar(x_indices + width/2, df_plot['Cubic Adjusted R²'], width, 
                label='Cubic Model', color='#FC8D62', linewidth=0.5)

# 圖表裝飾與排版
ax.set_ylabel('Adjusted R² Values', fontsize=12)
ax.set_ylim(0, 0.35)
ax.set_title('Comparison of linear and cubic model fit by disease', fontsize=14)
ax.set_xticks(x_indices)
ax.set_xticklabels(df_plot['Disease'], fontsize=11, rotation=0)
ax.legend(fontsize=11, loc='upper left')

# 在每根柱子上標註數值
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        # 確保即使是負值也能正確顯示
        label_y_pos = height + 0.005 if height >= 0 else height - 0.015
        ax.annotate(f'{height:.4f}',
                    xy=(rect.get_x() + rect.get_width() / 2, label_y_pos),
                    ha='center', va='bottom', fontsize=10)

autolabel(rects1)
autolabel(rects2)

# 加入背景格線，方便對齊數值
ax.grid(axis='y', linestyle='--', alpha=0.5)

# 調整佈局與邊界
plt.tight_layout()

# 儲存圖片
output_fig_path = os.path.join(output_path, "Figure_S3.png")
plt.savefig(output_fig_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"\n✨ 圖表已生成！檔案儲存至：{output_fig_path}")