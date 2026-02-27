import pandas as pd
import os
from functools import reduce

# --- 1. 設定路徑 ---
disease_input_dir = "../1-2_gender_adjustment_region"
exposure_dir = "../0-2_exposure_by_town"
cluster_file = "../PM25_cluster_2019.csv"
output_dir = "./3-2_gender_adjust+pollutants_region"  # 名字可之後改成 +pollutants

os.makedirs(output_dir, exist_ok=True)

# 區域映射表
region_map = {
    1: '高屏', 
    2: '雲嘉南', 
    3: '苗中彰投', 
    4: '北北基桃竹', 
    5: '宜花東'
}

# --- 2. 讀取分群 → Region 對照表 ---

df_cluster = pd.read_csv(cluster_file)
df_cluster['ID'] = df_cluster['ID'].astype(str).str.zfill(4)
df_cluster['Region'] = df_cluster['cluster'].map(region_map)

# --- 3. 處理所有空汙因子的「區域週平均」 ---

regional_pollutant_dfs = []

exposure_files = [
    f for f in os.listdir(exposure_dir)
    if f.endswith("_weekly_exposure_with_ID.csv")
]

for file_name in exposure_files:
    file_path = os.path.join(exposure_dir, file_name)

    # 例如 PM25_weekly_exposure_with_ID.csv → pm25
    pollutant = file_name.split("_")[0]

    df = pd.read_csv(file_path)
    df['ID'] = df['ID'].astype(str).str.zfill(4)
    df['year'] = df['year'].astype(int)
    df['week'] = df['week'].astype(int)

    # 合併 Region
    df = pd.merge(df, df_cluster[['ID', 'Region']], on='ID', how='inner')

    # 確認污染物欄位名稱
    pollutant_col = pollutant
    if pollutant_col not in df.columns:
        raise ValueError(f"❌ 找不到污染物欄位：{pollutant_col}")

    # 計算區域週平均
    df_region = (
        df.groupby(['Region', 'year', 'week'])[pollutant_col]
        .mean()
        .reset_index()
        .rename(columns={pollutant_col: pollutant})
    )

    df_region[pollutant] = df_region[pollutant].round(2)

    regional_pollutant_dfs.append(df_region)

    print(f"✅ 區域 {pollutant.upper()} 平均值計算完成")

# 合併所有污染物成一張表
df_regional_exposure_all = reduce(
    lambda left, right: pd.merge(
        left, right,
        on=['Region', 'year', 'week'],
        how='outer'
    ),
    regional_pollutant_dfs
)

print("\n✨ 所有區域空汙因子整合完成")

# --- 4. 合併進疾病資料 ---

disease_files = [f for f in os.listdir(disease_input_dir) if f.endswith('.csv')]

for file_name in disease_files:
    file_path = os.path.join(disease_input_dir, file_name)
    df_disease = pd.read_csv(file_path)

    df_disease['year'] = df_disease['year'].astype(int)
    df_disease['week'] = df_disease['week'].astype(int)

    df_final = pd.merge(
        df_disease,
        df_regional_exposure_all,
        on=['Region', 'year', 'week'],
        how='left'
    )

    # 輸出
    output_path = os.path.join(output_dir, file_name)
    df_final.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"📊 已完成區域多污染物合併：{file_name}")

print(f"\n🚀 所有檔案處理完畢，輸出於：{output_dir}")
