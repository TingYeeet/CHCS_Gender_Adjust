import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# 字型設定（確保中文能顯示）
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Microsoft YaHei', 'STHeiti']
plt.rcParams['axes.unicode_minus'] = False

# ---------- 路徑設定 ----------
input_dir = "./3-2_gender_adjust+pollutants_region"
output_dir = "./5_rf_feature_importance"

os.makedirs(output_dir, exist_ok=True)

# ---------- 設定 ----------
diseases = [
    "Allergicrhinitis",
    "Influenza",
    "URI",
    "急性Rhinosinusitis"
]

pollutants = [
    "PM25", "NO2", "NOx", "NO", "O3", "PM10", "SO2"
]

target_col = "raw_incidence"  # ← 若不同可改

# ---------- 主流程 ----------
for disease in diseases:
    file_path = os.path.join(input_dir, f"{disease}_regional_adjusted.csv")
    
    if not os.path.exists(file_path):
        print(f"⚠️ 找不到檔案: {file_path}，跳過。")
        continue
        
    df = pd.read_csv(file_path)

    # 只取需要欄位
    df_model = df[pollutants + [target_col]].dropna()

    X = df_model[pollutants]
    y = df_model[target_col]

    # Random Forest
    model = RandomForestRegressor(
        n_estimators=500,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X, y)

    # 取得特徵重要性並排序 (CSV 用降冪，圖表用升冪配合 barh)
    importance_df = pd.DataFrame({
        "pollutant": pollutants,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=True)

    # 1. 輸出 CSV (由高到低排序)
    csv_output_path = os.path.join(output_dir, f"{disease}_rf_feature_importance.csv")
    importance_df.sort_values("importance", ascending=False).to_csv(csv_output_path, index=False, encoding="utf-8-sig")

    # 2. 繪製橫向長條圖
    plt.figure(figsize=(10, 6))
    plt.barh(importance_df["pollutant"], importance_df["importance"], color='skyblue', edgecolor='navy')
    plt.xlabel("Importance Score")
    plt.ylabel("Pollutants")
    plt.title(f"Random Forest Feature Importance - {disease}")
    
    # 讓版面自動調整避免文字被切到
    plt.tight_layout()
    
    # 儲存圖片
    img_output_path = os.path.join(output_dir, f"{disease}_rf_importance.png")
    plt.savefig(img_output_path, dpi=300)
    plt.close() # 關閉當前圖表，釋放記憶體

    print(f"✅ {disease} Random Forest 特徵重要性與圖表完成")

print("\n✨ 所有疾病 RF 特徵重要性計算與繪圖完成")