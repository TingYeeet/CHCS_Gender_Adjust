import pandas as pd
import os

# --- 1. 設定路徑 ---
disease_input_dir = "../1-1_gender_adjustment_town"
exposure_dir = "../0-2_exposure_by_town"
output_dir = "./3-1_gender_adjust+pollutants_town"  # 名字之後可以再改成 +pollutants

os.makedirs(output_dir, exist_ok=True)

# --- 2. 讀取並整理所有空汙因子資料 ---

pollutant_dfs = []

exposure_files = [
    f for f in os.listdir(exposure_dir)
    if f.endswith("_weekly_exposure_with_ID.csv")
]

for file_name in exposure_files:
    file_path = os.path.join(exposure_dir, file_name)

    # 例如：PM25_weekly_exposure_with_ID.csv → PM25
    pollutant = file_name.split("_")[0]

    df = pd.read_csv(file_path)

    # 統一 ID / year / week
    df['ID1_CITY'] = df['ID'].astype(str).str.zfill(4)
    df['year'] = df['year'].astype(int)
    df['week'] = df['week'].astype(int)

    # 重新命名污染物欄位
    # if pollutant.upper() in df.columns:
    #     df.rename(columns={pollutant.upper(): pollutant}, inplace=True)

    # 只保留必要欄位
    df = df[['ID1_CITY', 'year', 'week', pollutant]]

    # 四捨五入
    df[pollutant] = df[pollutant].round(2)

    pollutant_dfs.append(df)

    print(f"✅ 載入空汙因子：{pollutant}")

# 將所有污染物資料合併成一張 exposure table
from functools import reduce

df_exposure_all = reduce(
    lambda left, right: pd.merge(
        left, right,
        on=['ID1_CITY', 'year', 'week'],
        how='outer'
    ),
    pollutant_dfs
)

print("\n✨ 所有空汙因子資料整合完成")

# --- 3. 遍歷疾病檔案並合併所有污染物 ---

disease_files = [f for f in os.listdir(disease_input_dir) if f.endswith('.csv')]

for file_name in disease_files:
    file_path = os.path.join(disease_input_dir, file_name)
    df_disease = pd.read_csv(file_path)

    df_disease['ID1_CITY'] = df_disease['ID1_CITY'].astype(str).str.zfill(4)
    df_disease['year'] = df_disease['year'].astype(int)
    df_disease['week'] = df_disease['week'].astype(int)

    df_final = pd.merge(
        df_disease,
        df_exposure_all,
        on=['ID1_CITY', 'year', 'week'],
        how='left'
    )

    # 基本欄位順序
    base_cols = [
        'ID1_CITY', 'C_NAME', 'year', 'week',
        'raw_case', 'raw_pop', 'raw_incidence',
        'sex_corrected_incidence'
    ]

    pollutant_cols = sorted([
        c for c in df_exposure_all.columns
        if c not in ['ID1_CITY', 'year', 'week']
    ])

    cols_order = base_cols + pollutant_cols
    existing_cols = [c for c in cols_order if c in df_final.columns]
    df_final = df_final[existing_cols]

    output_path = os.path.join(output_dir, file_name)
    df_final.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"📊 已完成鄉鎮級合併（多污染物）：{file_name}")

print(f"\n🚀 全部疾病檔案處理完成，輸出於：{output_dir}")
