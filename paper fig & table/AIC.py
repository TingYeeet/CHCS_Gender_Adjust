# AIC 的數值越小越好
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import statsmodels.api as sm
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

def analyze_aic_stats(df, outcome_name):
    """使用 statsmodels 執行線性與三次回歸並提取 AIC"""
    df.columns = [c.lower() for c in df.columns]
    x = df['pm2.5'].values
    y = df['sex_corrected_incidence'].values
    
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = len(x)
    
    if n < 10: return None

    # 1. 線性回歸 (Linear Model)
    # y = β0 + β1*x
    X_lin = sm.add_constant(x)
    model_lin = sm.OLS(y, X_lin).fit()
    aic_lin = model_lin.aic

    # 2. 三次回歸 (Cubic Model)
    # y = β0 + β1*x + β2*x^2 + β3*x^3
    X_cub = np.column_stack((x, x**2, x**3))
    X_cub = sm.add_constant(X_cub)
    model_cub = sm.OLS(y, X_cub).fit()
    aic_cub = model_cub.aic

    return {
        'Disease': outcome_name,
        'Linear AIC': aic_lin,
        'Cubic AIC': aic_cub
    }

# === 執行分析 ===
results = []
for outcome, filename in TARGET_DISEASES.items():
    file_path = os.path.join(data_path, filename)
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        res = analyze_aic_stats(df, outcome)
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
rects1 = ax.bar(x_indices - width/2, df_plot['Linear AIC'], width, 
                label='Linear Model', color='#8DA0CB', linewidth=0.5)
rects2 = ax.bar(x_indices + width/2, df_plot['Cubic AIC'], width, 
                label='Cubic Model', color='#FC8D62', linewidth=0.5)

# 圖表裝飾與排版
ax.set_ylabel('AIC Values', fontsize=12)
ax.set_title('Comparison of linear and cubic model fit by disease (AIC)', fontsize=14)
ax.set_xticks(x_indices)
ax.set_xticklabels(df_plot['Disease'], fontsize=11, rotation=0)

# AIC 的數字可能會很大（且可正可負），我們移除原本固定 R² 用的 ax.set_ylim
# 並自動計算合適的 y 軸範圍，確保柱子上的數字不會被切掉
all_aics = np.concatenate([df_plot['Linear AIC'].values, df_plot['Cubic AIC'].values])
y_min, y_max = all_aics.min(), all_aics.max()
margin = (y_max - y_min) * 0.15
# 如果都是正數，y_min 通常從 0 開始比較好看
ax.set_ylim(min(0, y_min - margin), y_max + margin)

# 在每根柱子上標註數值 (AIC 通常數字較大，顯示到小數點後 1 位或整數即可)
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        # 動態調整標籤位置以防負值顯示錯誤
        ax.annotate(f'{height:.1f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3 if height >= 0 else -12),  # 正值往上偏，負值往下偏
                    textcoords="offset points",
                    ha='center', va='bottom' if height >= 0 else 'top', fontsize=10)

autolabel(rects1)
autolabel(rects2)

# 圖例位置可以放在右上方或自動偵測，避免擋到柱子
ax.legend(fontsize=11, loc='best')

# 加入背景格線，方便對齊數值
ax.grid(axis='y', linestyle='--', alpha=0.5)

# 調整佈局與邊界
plt.tight_layout()

# 儲存圖片
output_fig_path = os.path.join(output_path, "Figure_S3_AIC.png")
plt.savefig(output_fig_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"\n✨ 圖表已生成！檔案儲存至：{output_fig_path}")