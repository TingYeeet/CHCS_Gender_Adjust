import os
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

# === 1. 設定路徑與初始化 ===
region_folder = "../3-2_gender_adjust+pm25_region"
output_folder = "./output/"
os.makedirs(output_folder, exist_ok=True)

# 疾病映射 (已移除 Overall)
disease_mapping = {
    "急性Rhinosinusitis_regional_adjusted.csv": "Acute sinusitis",
    "Allergicrhinitis_regional_adjusted.csv": "Allergic rhinitis",
    "URI_regional_adjusted.csv": "Upper respiratory infection (URI)",
    "Influenza_regional_adjusted.csv": "Influenza"
}

def get_regression_plot_data(df):
    """處理數據、建立模型並產生預測曲線與 CI"""
    df = df.dropna(subset=['pm2.5', 'sex_corrected_incidence', 'year', 'week']).copy()
    
    # 定義季節
    conditions = [
        (df['week'] >= 9) & (df['week'] <= 22), (df['week'] >= 23) & (df['week'] <= 35),
        (df['week'] >= 36) & (df['week'] <= 48), (df['week'] >= 49) | (df['week'] <= 8)
    ]
    df['season'] = np.select(conditions, ['Spring', 'Summer', 'Autumn', 'Winter'], default='Winter')
    
    # 建立模型
    df_reg = pd.get_dummies(df, columns=['year', 'season'], drop_first=True)
    adjust_cols = [c for c in df_reg.columns if 'year_' in c or 'season_' in c]
    X_cols = ['pm2.5'] + adjust_cols
    
    y = df_reg['sex_corrected_incidence']
    X = sm.add_constant(df_reg[X_cols])
    
    # 擬合模型
    model = sm.OLS(y, X.astype(float)).fit()
    
    # 產生預測用數據 (PM2.5 從最小值到最大值，其餘校正項取平均值)
    pm_range = np.linspace(df['pm2.5'].min(), df['pm2.5'].max(), 100)
    predict_df = pd.DataFrame({'const': 1, 'pm2.5': pm_range})
    for col in adjust_cols:
        predict_df[col] = df_reg[col].mean() # 固定共變量
        
    predictions = model.get_prediction(predict_df).summary_frame(alpha=0.05)
    return df['pm2.5'], df['sex_corrected_incidence'], pm_range, predictions

# === 2. 執行計算與繪圖 (改為 2x2 佈局) ===
# 調整畫布大小以適應 2x2 佈局
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

# 取得要繪製的疾病清單
plot_list = list(disease_mapping.keys())

for i, key in enumerate(plot_list):
    ax = axes[i]
    path = os.path.join(region_folder, key)
    
    if os.path.exists(path):
        df_input = pd.read_csv(path)
        title = disease_mapping[key]
        
        # 獲取繪圖數據
        x_raw, y_raw, x_fit, preds = get_regression_plot_data(df_input)
        
        # 繪製原始散點 (背景)
        ax.scatter(x_raw, y_raw, color='lightblue', alpha=0.5, s=20)
        
        # 繪製校正後擬合線 (前景)
        ax.plot(x_fit, preds['mean'], 'r-', lw=2, label='Adjusted Fit')
        
        # 繪製 95% 信心區間陰影
        ax.fill_between(x_fit, preds['mean_ci_lower'], preds['mean_ci_upper'], color='#D62728', alpha=0.2, label='95% CI')
        
        # 圖表樣式設定
        ax.set_title(title, fontsize=12, pad=10)
        ax.set_xlabel('PM2.5 (µg/m³)', fontsize=10)
        ax.set_ylabel('Standardized Incidence (‰)')
        
        # 移除上方與右方邊框，保持簡潔
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # 僅在第一個子圖顯示圖例
        if i == 0:
            ax.legend(loc='upper left', frameon=False, fontsize=9)
    else:
        ax.text(0.5, 0.5, f'Missing file: {key}', ha='center', va='center')

# 設定總標題並調整佈局
plt.suptitle("Multivariable linear associations between weekly PM2.5 concentration and upper airway disease incidence", 
             fontsize=14, y=0.98)

# 調整子圖間距，保留標題空間
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

# 儲存圖片
output_path = os.path.join(output_folder, "Figure3.png")
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"✅ Figure 3 (4-Panel) 已生成：{output_path}")