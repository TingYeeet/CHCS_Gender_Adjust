import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import warnings
import statsmodels.api as sm

warnings.filterwarnings('ignore')

# === 1. 參數與路徑設定 ===
data_path = "../3-2_gender_adjust+pm25_region"
output_path = "./output/"
os.makedirs(output_path, exist_ok=True)

# 設定字體
plt.rcParams['font.sans-serif'] = ['Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

TARGET_DISEASES = {
    'Acute sinusitis': '急性Rhinosinusitis_regional_adjusted.csv',
    'Allergic rhinitis': 'Allergicrhinitis_regional_adjusted.csv',
    'Upper respiratory infection (URI)': 'URI_regional_adjusted.csv',
    'Influenza': 'Influenza_regional_adjusted.csv'
}

# === 2. 建立畫布 (4列 x 2行 = 8個子圖) ===
# figsize 提高，避免四種疾病被擠壓
fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(14, 18))

print("🚀 正在生成 8 張殘差分析圖 (Linear vs Cubic)...")

for i, (disease_name, filename) in enumerate(TARGET_DISEASES.items()):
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

    # --- 模型擬合與計算殘差 (改用 statsmodels 以方便取值) ---
    # 1. 線性模型
    X_lin = sm.add_constant(x)
    model_lin = sm.OLS(y, X_lin).fit()
    y_pred_lin = model_lin.predict(X_lin)
    resid_lin = model_lin.resid

    # 2. 三次模型
    X_cub = sm.add_constant(np.column_stack((x, x**2, x**3)))
    model_cub = sm.OLS(y, X_cub).fit()
    y_pred_cub = model_cub.predict(X_cub)
    resid_cub = model_cub.resid

    # === 繪圖 ===
    # 定義子圖位置
    ax_lin = axes[i, 0]  # 左行 (Linear)
    ax_cub = axes[i, 1]  # 右行 (Cubic)

    # --- 左圖: Linear Residuals ---
    ax_lin.scatter(y_pred_lin, resid_lin, color='#8DA0CB', alpha=0.6, s=15)
    ax_lin.axhline(0, color='red', linestyle='--', linewidth=1.5)
    ax_lin.set_title(f'{disease_name} - Linear Model', fontsize=12)
    ax_lin.set_xlabel('Predicted Incidence (‰)', fontsize=10)
    ax_lin.set_ylabel('Residuals', fontsize=10)
    
    # 統一 Y 軸範圍方便比對
    y_max_abs = max(abs(resid_lin.min()), abs(resid_lin.max())) * 1.1
    ax_lin.set_ylim(-y_max_abs, y_max_abs)
    
    # --- 右圖: Cubic Residuals ---
    ax_cub.scatter(y_pred_cub, resid_cub, color='#FC8D62', alpha=0.6, s=15)
    ax_cub.axhline(0, color='red', linestyle='--', linewidth=1.5)
    ax_cub.set_title(f'{disease_name} - Cubic Model', fontsize=12)
    ax_cub.set_xlabel('Predicted Incidence (‰)', fontsize=10)
    ax_cub.set_ylabel('Residuals', fontsize=10)
    
    # 與左圖共用同樣的 Y 軸範圍
    ax_cub.set_ylim(-y_max_abs, y_max_abs)

    # 簡潔風格調整
    for ax in [ax_lin, ax_cub]:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='y', linestyle=':', alpha=0.5)

# === 3. 整體標題與儲存 ===
plt.suptitle("Residual analysis: Comparison of linear and cubic models across diseases", 
             fontsize=16, y=0.98)

# 調整各子圖間的間距
plt.tight_layout(rect=[0, 0.03, 1, 0.96], h_pad=2.0, w_pad=1.5)

output_fig = os.path.join(output_path, "Residual_Plots.png")
plt.savefig(output_fig, dpi=300, bbox_inches='tight')
plt.close()

print(f"✨ 分析完成！包含 8 個子圖的殘差圖已儲存至: {output_fig}")