import pandas as pd
import os

# --- 1. 設定路徑 ---
disease_input_dir = "./1-2_gender_adjustment_region"
exposure_file = "./0-2_exposure_by_town/PM25_weekly_exposure_with_ID.csv"
cluster_file = "./PM25_cluster_2019.csv"
output_dir = "./3-2_gender_adjust+pm25_region"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 區域映射表 (與您之前的設定一致)
region_map = {
    1: '高屏', 
    2: '雲嘉南', 
    3: '苗中彰投', 
    4: '北北基桃竹', 
    5: '宜花東'
}

# --- 2. 處理 PM2.5 區域平均資料 ---

# 讀取分群對應表
df_cluster = pd.read_csv(cluster_file)
df_cluster['ID'] = df_cluster['ID'].astype(str).str.zfill(4)
df_cluster['Region'] = df_cluster['cluster'].map(region_map)

# 讀取 PM2.5 原始資料
df_pm25 = pd.read_csv(exposure_file)
df_pm25['ID'] = df_pm25['ID'].astype(str).str.zfill(4)

# 合併分群資訊，取得 Region 欄位
df_pm25_with_region = pd.merge(df_pm25, df_cluster[['ID', 'Region']], on='ID', how='inner')

# 計算區域週平均 (Region, year, week)
# 這裡使用 mean()，若有特定計算邏輯可修改
df_regional_pm25 = df_pm25_with_region.groupby(['Region', 'year', 'week'])['PM25'].mean().reset_index()
df_regional_pm25.rename(columns={'PM25': 'pm2.5'}, inplace=True)
df_regional_pm25['pm2.5'] = df_regional_pm25['pm2.5'].round(3)

print(f"✅ 區域 PM2.5 平均值計算完成。")

# --- 3. 遍歷疾病檔案並進行合併 ---

disease_files = [f for f in os.listdir(disease_input_dir) if f.endswith('.csv')]

for file_name in disease_files:
    # 讀取疾病資料
    file_path = os.path.join(disease_input_dir, file_name)
    df_disease = pd.read_csv(file_path)
    
    # 確保合併鍵的型別一致
    df_disease['year'] = df_disease['year'].astype(int)
    df_disease['week'] = df_disease['week'].astype(int)
    
    # 合併 PM2.5 資料 (以疾病資料為主)
    df_final = pd.merge(
        df_disease, 
        df_regional_pm25, 
        on=['Region', 'year', 'week'], 
        how='left'
    )
    
    # 輸出結果
    output_path = os.path.join(output_dir, file_name)
    df_final.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"📊 已完成合併並輸出：{output_path}")

print(f"\n✨ 所有檔案處理完畢，請至 {output_dir} 查看結果。")