import os
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress, pearsonr, spearmanr

# === 字型設定 ===
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Microsoft YaHei', 'STHeiti']
plt.rcParams['axes.unicode_minus'] = False

# === 1. 路徑設定 ===
input_folder = "./3_gender_adjust+pm25"
output_folder = "./4-2_single_region" # 重新命名輸出資料夾
upper_folder = os.path.join(output_folder, "upper")
lower_folder = os.path.join(output_folder, "lower")
os.makedirs(upper_folder, exist_ok=True)
os.makedirs(lower_folder, exist_ok=True)

# === 2. 顏色與分類設定 ===
region_colors = {
    "高屏": "#D62728",
    "雲嘉南": "#FF7F0E",
    "苗中彰投": "#BCBD22",
    "北北基桃竹": "#2CA02C",
    "宜花東": "#1F77B4"
}

# 疾病分類 (與檔名匹配)
upper_respiratory = ["URI", "急性Rhinosinusitis", "Allergicrhinitis", "Influenza"]
lower_respiratory = ["急性Bronchitis", "慢性Bronchitis", "Pneumonia", "氣喘"]

# === 3. 讀取每個疾病檔案 ===
for file in os.listdir(input_folder):
    # 修改匹配的後綴
    if not file.endswith("_regional_adjusted.csv"):
        continue

    disease_name = file.replace("_regional_adjusted.csv", "")
    print(f"=== 處理分區散布圖（性別校正版）：{disease_name} ===")

    # 判斷分類路徑
    if disease_name in upper_respiratory:
        save_folder = upper_folder
    elif disease_name in lower_respiratory:
        save_folder = lower_folder
    else:
        save_folder = output_folder

    # 讀取資料
    df = pd.read_csv(os.path.join(input_folder, file))
    
    # 修改欄位名稱
    x_col = "pm2.5"
    y_col = "sex_corrected_incidence"
    
    df = df.dropna(subset=[x_col, y_col])

    # === 對每個地區個別畫圖 ===
    for region, color in region_colors.items():
        # 注意此處 Region 欄位首字母大寫
        df_region = df[df["Region"] == region]
        if df_region.empty:
            continue

        # 計算 Pearson / Spearman
        pearson_r, _ = pearsonr(df_region[x_col], df_region[y_col])
        spearman_r, _ = spearmanr(df_region[x_col], df_region[y_col])

        # 線性回歸
        slope, intercept, *_ = linregress(df_region[x_col], df_region[y_col])
        x_vals = sorted(df_region[x_col])
        y_vals = [slope * x + intercept for x in x_vals]

        # 畫圖
        plt.figure(figsize=(7, 5))
        plt.scatter(
            df_region[x_col], df_region[y_col],
            label=f"{region}", color=color, alpha=0.7
        )
        plt.plot(x_vals, y_vals, color=color, linestyle="-", linewidth=1.5)

        plt.title(f"{disease_name} — {region}\nPM2.5 與 性別校正就診率 散布圖", fontsize=13)
        plt.xlabel("PM2.5 週平均暴露量 (μg/m³)", fontsize=11)
        plt.ylabel("性別校正就診率 (‰)", fontsize=11)
        plt.grid(alpha=0.3)

        # 左上角文字資訊
        text = (
            f"Pearson r = {pearson_r:.3f}\n"
            f"Spearman ρ = {spearman_r:.3f}\n"
            f"Slope = {slope:.4f}"
        )
        plt.text(
            0.02, 0.98, text,
            transform=plt.gca().transAxes,
            fontsize=9,
            verticalalignment='top',
            bbox=dict(facecolor='white', edgecolor='black',
                      boxstyle='round,pad=0.4', alpha=0.8)
        )

        # 儲存
        output_path = os.path.join(save_folder, f"{disease_name}_{region}_sex_adj_scatter.png")
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()

        print(f"✅ 已輸出：{output_path}")

print("\n🎯 所有疾病的分區（性別校正版）散布圖繪製完成！")