import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
import warnings

warnings.filterwarnings('ignore')

# === 1. 參數與路徑設定 ===
data_path = "../3-2_gender_adjust+pm25_region"
output_path = "./output/"
os.makedirs(output_path, exist_ok=True)

# 設定字體
plt.rcParams['font.sans-serif'] = ['Arial', 'Microsoft JhengHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

TARGET_DISEASES = {
    'Acute sinusitis': '急性Rhinosinusitis_regional_adjusted.csv',
    'Allergic rhinitis': 'Allergicrhinitis_regional_adjusted.csv',
    'Upper respiratory infection (URI)': 'URI_regional_adjusted.csv',
    'Influenza': 'Influenza_regional_adjusted.csv'
}

def get_adjusted_r2(y_true, y_pred, n, k):
    """計算 Adjusted R2"""
    r2 = r2_score(y_true, y_pred)
    return 1 - (1 - r2) * (n - 1) / (n - k - 1)

# === 2. 建立畫布 (2x2) ===
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
axes = axes.flatten()

print("🚀 正在生成 Figure 4: Linear vs Cubic 模型對比圖...")

for i, (disease_name, filename) in enumerate(TARGET_DISEASES.items()):
    ax = axes[i]
    file_full_path = os.path.join(data_path, filename)
    
    if not os.path.exists(file_full_path):
        print(f"⚠️ 找不到檔案: {filename}")
        continue

    # 讀取並清理數據
    df = pd.read_csv(file_full_path)
    df.columns = [c.lower() for c in df.columns]
    x = df['pm2.5'].values
    y = df['sex_corrected_incidence'].values
    
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = len(x)

    # --- 模型擬合 ---
    # 1. 線性模型
    lin_coeffs = np.polyfit(x, y, 1)
    lin_poly = np.poly1d(lin_coeffs)
    y_pred_lin = lin_poly(x)
    adj_r2_lin = get_adjusted_r2(y, y_pred_lin, n, k=1)

    # 2. 三次模型
    cub_coeffs = np.polyfit(x, y, 3)
    cub_poly = np.poly1d(cub_coeffs)
    y_pred_cub = cub_poly(x)
    adj_r2_cub = get_adjusted_r2(y, y_pred_cub, n, k=3)

    # --- 繪圖 ---
    # 原始數據點 (淺灰色背景)
    ax.scatter(x, y, color='lightblue', alpha=0.5, s=20, label='Actual Data' if i==0 else "")
    
    # 產生平滑曲線用的 X 軸數據
    x_range = np.linspace(x.min(), x.max(), 500)
    
    # 繪製線性擬合線
    ax.plot(x_range, lin_poly(x_range), 'b-', linestyle='--', lw=2, 
            label=f'Linear (Adj.R²: {adj_r2_lin:.3f})')
    
    # 繪製三次擬合線
    ax.plot(x_range, cub_poly(x_range), 'r-', linestyle='-', lw=2.5, 
            label=f'Cubic (Adj.R²: {adj_r2_cub:.3f})')

    # 子圖設定
    ax.set_title(disease_name, fontsize=13)
    ax.set_xlabel('PM2.5 (µg/m³)', fontsize=10)
    ax.set_ylabel('Incidence (‰)', fontsize=10)
    ax.legend(fontsize=9, frameon=False, loc='upper left')
    
    # 簡潔風格調整
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(False)

# === 3. 整體標題與儲存 ===
plt.suptitle("Comparison of linear and cubic exposure–response models", 
             fontsize=16, y=0.96)

plt.tight_layout(rect=[0, 0.03, 1, 0.93])

output_fig = os.path.join(output_path, "Figure4.png")
plt.savefig(output_fig, dpi=300, bbox_inches='tight')
plt.close()

print(f"✨ 分析完成！Figure 4 已儲存至: {output_fig}")