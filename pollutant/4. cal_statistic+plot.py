import pandas as pd
import os
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

# === 1. 設定與路徑 ===
# 字型設定（確保中文能顯示）
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Microsoft YaHei', 'STHeiti']
plt.rcParams['axes.unicode_minus'] = False

input_dir = "./3-2_gender_adjust+pollutants_region"
output_dir = "./4_pollutant_region_statistics"
os.makedirs(output_dir, exist_ok=True)

diseases = ["Allergicrhinitis", "Influenza", "URI", "急性Rhinosinusitis"]
pollutants = ["PM25", "NO2", "NOx", "NO", "O3", "PM10", "SO2"]
target_col = "raw_incidence"

# === 2. 讀取疾病資料 ===
disease_data = {}
for file in os.listdir(input_dir):
    if not file.endswith(".csv"):
        continue
    for disease in diseases:
        if disease in file:
            df = pd.read_csv(os.path.join(input_dir, file))
            disease_data[disease] = df
            print(f"✅ 載入疾病資料：{disease}")
            break

# === 3. 計算統計量並整理 R² Matrix ===
# 準備一個空的 DataFrame 來存所有的 R2 數值，方便後續繪圖
r2_matrix = pd.DataFrame(index=pollutants, columns=diseases)

for pollutant in pollutants:
    results = []
    for disease in diseases:
        if disease not in disease_data:
            continue
        
        df = disease_data[disease]
        if pollutant not in df.columns:
            print(f"⚠️ {pollutant} 不在 {disease}，略過")
            continue

        valid_df = df[[pollutant, target_col]].dropna()

        if len(valid_df) < 10:
            print(f"⚠️ {disease} × {pollutant} 樣本不足")
            continue

        # 計算相關係數
        r, p = pearsonr(valid_df[pollutant], valid_df[target_col])
        r2 = r ** 2
        
        # 填入 Matrix 用於繪圖
        r2_matrix.loc[pollutant, disease] = r2

        # 儲存個別詳細統計資料
        results.append({
            "Disease": disease,
            "Correlation": round(r, 3),
            "R_squared": round(r2, 4),
            "P_value": "<0.001" if p < 0.001 else round(p, 4)
        })

    # 輸出每個污染物一份 CSV
    if results:
        df_result = pd.DataFrame(results)
        output_csv = os.path.join(output_dir, f"{pollutant.upper()}_region_stats.csv")
        df_result.to_csv(output_csv, index=False, encoding="utf-8-sig")
        print(f"📊 CSV 輸出完成：{pollutant.upper()}")

# 轉型為 float 確保繪圖正常
r2_matrix = r2_matrix.astype(float).fillna(0)

# === 4. 繪製分組長條圖 ===
x = np.arange(len(pollutants))  # X 軸座標
bar_width = 0.2
plt.figure(figsize=(12, 6))

for i, disease in enumerate(diseases):
    # 畫出每個疾病的長條
    bars = plt.bar(
        x + (i * bar_width), 
        r2_matrix[disease], 
        width=bar_width, 
        label=disease
    )

    # 在 bar 上方標註數值
    for bar in bars:
        height = bar.get_height()
        if height > 0:  # 有數值才標註
            plt.text(
                bar.get_x() + bar.get_width() / 2, 
                height, 
                f"{height:.3f}", 
                ha="center", va="bottom", fontsize=7
            )

# 圖表細節設定
plt.xticks(x + bar_width * (len(diseases) - 1) / 2, pollutants)
plt.ylabel("R² (Coefficient of Determination)")
plt.xlabel("Air Pollutants")
plt.title("R² between Air Pollutants and Upper Respiratory Diseases (Region Level)")
plt.legend(title="Diseases")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()

# === 5. 輸出圖檔 ===
output_img = os.path.join(output_dir, "R2_barplot_pollutant_vs_disease.png")
plt.savefig(output_img, dpi=300)
plt.close()

print(f"\n🚀 分析與繪圖全數完成！")
print(f"📂 統計結果與圖表皆儲存在：{output_dir}")