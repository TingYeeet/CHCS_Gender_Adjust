import os
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

# === 1. 設定與初始化 ===
region_folder = "../3-2_gender_adjust+pm25_region"
output_folder = "./output/"
os.makedirs(output_folder, exist_ok=True)

# 疾病對應 (讀取所有相關檔案來進行合併分析)
disease_filenames = [
    "急性Rhinosinusitis_regional_adjusted.csv",
    "Allergicrhinitis_regional_adjusted.csv",
    "URI_regional_adjusted.csv",
    "Influenza_regional_adjusted.csv"
]

# 定義 Cluster 映射
region_map = {
    '高屏': 'C1',
    '雲嘉南': 'C2',
    '苗中彰投': 'C3',
    '北北基桃竹': 'C4',
    '宜花東': 'C5'
}

# 定義 Cluster 顏色
CLUSTER_COLORS = {
    '高屏': '#D62728',          # C1 - 紅色
    '雲嘉南': '#BCBD22',        # C2 - 橄欖黃
    '苗中彰投': '#FF7F0E',      # C3 - 橘色
    '北北基桃竹': '#2CA02C',    # C4 - 綠色
    '宜花東': '#1F77B4'         # C5 - 藍色
}

def calculate_regression(df, label, region_name):
    df = df.dropna(subset=['pm2.5', 'sex_corrected_incidence', 'year', 'week'])
    if len(df) < 5: return None

    # 建立季節變數
    conditions = [
        (df['week'] >= 9) & (df['week'] <= 22),   # Spring
        (df['week'] >= 23) & (df['week'] <= 35),  # Summer
        (df['week'] >= 36) & (df['week'] <= 48),  # Autumn
        (df['week'] >= 49) | (df['week'] <= 8)    # Winter
    ]
    df['season'] = np.select(conditions, ['Spring', 'Summer', 'Autumn', 'Winter'], default='Winter')

    # 多變量線性回歸
    df_reg = pd.get_dummies(df, columns=['year', 'season'], drop_first=True)
    adjust_cols = [c for c in df_reg.columns if 'year_' in c or 'season_' in c]
    X_cols = ['pm2.5'] + adjust_cols
    
    y = df_reg['sex_corrected_incidence']
    X = sm.add_constant(df_reg[X_cols])
    
    try:
        model = sm.OLS(y, X.astype(float)).fit()
        return {
            'Label': label,
            'Region': region_name, # 記錄區域名稱以提取顏色
            'Beta': model.params['pm2.5'],
            'Lower': model.conf_int().loc['pm2.5', 0],
            'Upper': model.conf_int().loc['pm2.5', 1]
        }
    except:
        return None

# === 2. 執行計算 ===
all_dfs = []
for filename in disease_filenames:
    path = os.path.join(region_folder, filename)
    if os.path.exists(path):
        all_dfs.append(pd.read_csv(path))

if all_dfs:
    pooled_df = pd.concat(all_dfs, ignore_index=True)
    
    # 僅針對 C1-C5 進行分析
    plot_results = []
    # 按照 C1 -> C5 的順序處理
    for region_name in ['高屏', '雲嘉南', '苗中彰投', '北北基桃竹', '宜花東']:
        cluster_id = region_map[region_name]
        sub_df = pooled_df[pooled_df['Region'] == region_name]
        res = calculate_regression(sub_df, cluster_id, region_name)
        if res: plot_results.append(res)

    # === 3. 繪圖 (Figure 5) ===
    plot_df = pd.DataFrame(plot_results)
    # 反轉順序讓圖表從上往下是 C1 -> C5
    plot_df = plot_df.iloc[::-1]

    plt.figure(figsize=(8, 5))
    y_pos = np.arange(len(plot_df))
    
    # 繪製 Forest Plot (為每個群集單獨繪製顏色)
    for i, (_, row) in enumerate(plot_df.iterrows()):
        color = CLUSTER_COLORS[row['Region']]
        plt.errorbar(row['Beta'], y_pos[i], 
                     xerr=[[row['Beta'] - row['Lower']], [row['Upper'] - row['Beta']]],
                     fmt='s', color=color, capsize=8, markersize=8, linewidth=2)

    # 移除原點紅虛線 (註解掉或刪除 plt.axvline)
    # plt.axvline(0, color='red', linestyle='--', linewidth=1)

    plt.yticks(y_pos, plot_df['Label'], fontsize=12)
    plt.xlabel('Adjusted β (Slope per 1 µg/m³ PM2.5)', fontsize=12)
    plt.title('Regional variation in exposure-response slopes', fontsize=13, pad=20)

    # 在圖表右側增加數值標註
    for i, (_, row) in enumerate(plot_df.iterrows()):
        plt.text(plt.xlim()[1] * 1.02, i, f"β: {row['Beta']:.4f}\n95% CI: [{row['Lower']:.3f}, {row['Upper']:.3f}]", 
                 va='center', fontsize=10)

    plt.grid(axis='x', linestyle=':', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "Figure5.png"), dpi=300)
    print("圖表已更新，原點紅虛線已移除，C1-C5皆套用自定義顏色，並儲存至 output 資料夾。")
else:
    print("未找到對應資料，請確認資料夾路徑與檔案名稱。")