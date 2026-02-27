# Log-Likelihood 的數值越大 (例如-200 比 -250 大) 代表模型擬合得越好
# Likelihood：假設現在建立的模型就是世界的真理，那麼在這個模型下，發生手上這組真實數據的機率有多高？
# LR Statistic 衡量 cubic 比 linear 多解釋了多少數據的真實特徵，數值越大代表提升越多
# P-value 代表這個提升是否具有統計顯著性
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import chi2
import warnings

warnings.filterwarnings('ignore')

# === 參數設定 ===
data_path = "../3-2_gender_adjust+pm25_region"
output_path = "./output/"
os.makedirs(output_path, exist_ok=True)

# 設定圖表字體與樣式
plt.rcParams['font.sans-serif'] = ['Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# 疾病映射 (與 CSV 檔名對應)
TARGET_DISEASES = {
    'Acute sinusitis': '急性Rhinosinusitis_regional_adjusted.csv',
    'Allergic rhinitis': 'Allergicrhinitis_regional_adjusted.csv',
    'Upper respiratory infection (URI)': 'URI_regional_adjusted.csv',
    'Influenza': 'Influenza_regional_adjusted.csv'
}

def analyze_lrt_stats(df, outcome_name):
    """使用 statsmodels 執行線性與三次回歸，並進行 Likelihood Ratio Test"""
    df.columns = [c.lower() for c in df.columns]
    x = df['pm2.5'].values
    y = df['sex_corrected_incidence'].values
    
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = len(x)
    
    if n < 10: return None

    # 1. 線性回歸 (Null Model)
    X_lin = sm.add_constant(x)
    model_lin = sm.OLS(y, X_lin).fit()
    llf_lin = model_lin.llf        # 提取 Log-Likelihood
    df_lin = model_lin.df_model    # 模型自由度

    # 2. 三次回歸 (Alternative Model)
    X_cub = np.column_stack((x, x**2, x**3))
    X_cub = sm.add_constant(X_cub)
    model_cub = sm.OLS(y, X_cub).fit()
    llf_cub = model_cub.llf        # 提取 Log-Likelihood
    df_cub = model_cub.df_model    # 模型自由度

    # 3. 似然比檢定 (Likelihood Ratio Test)
    # 統計量公式: LR = -2 * (LL_null - LL_alt)
    lr_stat = -2 * (llf_lin - llf_cub)
    
    # 計算自由度差異 (Cubic 有 3 個變數，Linear 有 1 個，差異為 2)
    df_diff = df_cub - df_lin
    
    # 計算 P-value (使用卡方分配)
    p_value = chi2.sf(lr_stat, df_diff)

    return {
        'Disease': outcome_name,
        'Linear Log-Likelihood': llf_lin,
        'Cubic Log-Likelihood': llf_cub,
        'LR Statistic': lr_stat,
        'P-value': p_value
    }

# === 執行分析 ===
results = []
for outcome, filename in TARGET_DISEASES.items():
    file_path = os.path.join(data_path, filename)
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        res = analyze_lrt_stats(df, outcome)
        if res: results.append(res)
    else:
        print(f"⚠️ 找不到檔案: {file_path}")

if not results:
    print("❌ 沒有分析任何資料，程式結束。")
    exit()

df_plot = pd.DataFrame(results)

# 儲存 LRT 數據表格
csv_output = os.path.join(output_path, "LRT_Results_Table.csv")
df_plot.to_csv(csv_output, index=False, encoding='utf-8-sig')
print(f"📊 LRT 統計數據已儲存至: {csv_output}")

# === 繪製長條圖 (Grouped Bar Plot) ===
# 確保圖表按照指定順序顯示
order = ["Acute sinusitis", "Allergic rhinitis", "Upper respiratory infection (URI)", "Influenza"]
df_plot['sort'] = df_plot['Disease'].map({name: i for i, name in enumerate(order)})
df_plot = df_plot.sort_values('sort').drop('sort', axis=1).reset_index(drop=True)

# 設定長條圖的 X 軸與寬度
x_indices = np.arange(len(df_plot['Disease']))
width = 0.35  

fig, ax = plt.subplots(figsize=(11, 7))

# 畫兩組長條圖
rects1 = ax.bar(x_indices - width/2, df_plot['Linear Log-Likelihood'], width, 
                label='Linear Model', color='#8DA0CB', linewidth=0.5)
rects2 = ax.bar(x_indices + width/2, df_plot['Cubic Log-Likelihood'], width, 
                label='Cubic Model', color='#FC8D62', linewidth=0.5)

# 圖表裝飾與排版
ax.set_ylabel('Log-Likelihood', fontsize=12)
ax.set_title('Comparison of linear and cubic model fit by disease (LRT)', fontsize=14)
ax.set_xticks(x_indices)
ax.set_xticklabels(df_plot['Disease'], fontsize=11, rotation=0)

# 動態調整 Y 軸，讓上方留出空間放 P-value 文字盒
all_llfs = np.concatenate([df_plot['Linear Log-Likelihood'].values, df_plot['Cubic Log-Likelihood'].values])
y_min, y_max = all_llfs.min(), all_llfs.max()
margin = (y_max - y_min) * 0.4  # 加大 margin 給 P-value 標籤
ax.set_ylim(min(0, y_min - margin*0.5), y_max + margin)

# 在每根柱子上標註 Log-Likelihood 數值
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.1f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3 if height >= 0 else -12),
                    textcoords="offset points",
                    ha='center', va='bottom' if height >= 0 else 'top', fontsize=10)

autolabel(rects1)
autolabel(rects2)

# 在上方添加 Likelihood Ratio Test (LRT) 的結果文字框
for i, row in df_plot.iterrows():
    # 若 p-value 極小則使用科學記號
    p_val_text = f"P-value: < 0.001" if row['P-value'] < 0.001 else f"P-value: {row['P-value']:.3f}"
    box_text = f"LR Stat: {row['LR Statistic']:.2f}\n{p_val_text}"
    
    ax.text(x_indices[i], y_max + margin * 0.4, box_text,
            ha='center', va='center', fontsize=10, 
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray', boxstyle='round,pad=0.4'))

# 調整圖例位置與樣式
ax.legend(fontsize=11, loc='lower right')

# 加入背景格線，方便對齊數值
ax.grid(axis='y', linestyle='--', alpha=0.5)

# 調整佈局與邊界
plt.tight_layout()

# 儲存圖片
output_fig_path = os.path.join(output_path, "Figure_S3_LRT.png")
plt.savefig(output_fig_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"✨ LRT 圖表已生成！檔案儲存至：{output_fig_path}")