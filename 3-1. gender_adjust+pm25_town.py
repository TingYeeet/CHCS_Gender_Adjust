import pandas as pd
import os

# --- 1. 設定路徑 ---
# 來源：鄉鎮級別的疾病校正資料
disease_input_dir = "./1-1_gender_adjustment_town"
# 來源：鄉鎮級別的 PM2.5 暴露資料
exposure_file = "./0-2_exposure_by_town/PM25_weekly_exposure_with_ID.csv"
# 輸出目錄
output_dir = "./3-1_gender_adjust+pm25_town"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# --- 2. 處理 PM2.5 鄉鎮資料 ---

# 讀取 PM2.5 原始資料
df_pm25 = pd.read_csv(exposure_file)

# 關鍵：統一 ID 格式與名稱，以便與疾病資料合併
# 疾病資料使用的是 'ID1_CITY'，PM2.5 使用的是 'ID'
df_pm25['ID1_CITY'] = df_pm25['ID'].astype(str).str.zfill(4)
df_pm25.rename(columns={'PM25': 'pm2.5'}, inplace=True)

# 只保留合併所需的欄位，避免重複
df_pm25_clean = df_pm25[['ID1_CITY', 'year', 'week', 'pm2.5']]

# 四捨五入
df_pm25_clean['pm2.5'] = df_pm25_clean['pm2.5'].round(3)

print(f"✅ 鄉鎮級 PM2.5 資料讀取完成。")

# --- 3. 遍歷疾病檔案並進行合併 ---

disease_files = [f for f in os.listdir(disease_input_dir) if f.endswith('.csv')]

for file_name in disease_files:
    # 讀取疾病資料 (ID1_CITY, C_NAME, year, week, raw_case, raw_pop, raw_incidence, sex_corrected_incidence)
    file_path = os.path.join(disease_input_dir, file_name)
    df_disease = pd.read_csv(file_path)
    
    # 確保合併鍵的型別與格式一致
    df_disease['ID1_CITY'] = df_disease['ID1_CITY'].astype(str).str.zfill(4)
    df_disease['year'] = df_disease['year'].astype(int)
    df_disease['week'] = df_disease['week'].astype(int)
    
    # 執行合併 (以疾病資料為主，進行左合併)
    # 合併鍵：ID1_CITY, year, week
    df_final = pd.merge(
        df_disease, 
        df_pm25_clean, 
        on=['ID1_CITY', 'year', 'week'], 
        how='left'
    )
    
    # 依照要求的順序排列欄位
    cols_order = [
        'ID1_CITY', 'C_NAME', 'year', 'week', 
        'raw_case', 'raw_pop', 'raw_incidence', 
        'sex_corrected_incidence', 'pm2.5'
    ]
    
    # 確保欄位存在 (預防萬一)
    existing_cols = [c for c in cols_order if c in df_final.columns]
    df_final = df_final[existing_cols]
    
    # 輸出結果
    output_path = os.path.join(output_dir, file_name)
    df_final.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"📊 已完成鄉鎮級合併：{file_name}")

print(f"\n✨ 所有鄉鎮級檔案處理完畢，請至 {output_dir} 查看結果。")