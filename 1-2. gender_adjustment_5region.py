import pandas as pd
import numpy as np
import os

# 確保輸出目錄存在
output_dir = "./1-2_gender_adjustment_region"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# --- 設定檔案路徑 ---
file1_path = './0-4_每週呼吸道疾病就醫人數/2016-2019 年每週呼吸道疾病就醫人數.xlsx'
file2_path = './0-5_各鄉鎮在保人數分布/2016-2019 年各鄉鎮在保人數分布.xlsx'
file3_path = './PM25_cluster_2019.csv' 

region_map = {1: '高屏', 2: '雲嘉南', 3: '苗中彰投', 4: '北北基桃竹', 5: '宜花東'}

# --- 步驟 0: 讀取分群資訊 (建立過濾基準) ---
def create_region_mapping(file_path, rank_map):
    df = pd.read_csv(file_path)
    df['Region'] = df['cluster'].map(rank_map)
    df['ID1_CITY'] = df['ID'].astype(str).str.zfill(4)
    # 這裡我們只回傳有對應到 Region 的 ID 列表
    return df[['ID1_CITY', 'Region']].dropna()

df_region_mapping = create_region_mapping(file3_path, region_map)
valid_ids = df_region_mapping['ID1_CITY'].unique() # 這是程式 B 認可的 ID 清單

# --- 步驟 1: 讀取原始資料 (帶性別) ---
def read_disease_data(file_path):
    xls = pd.ExcelFile(file_path)
    all_cases = []
    for sheet_name in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name)
        df['Disease'] = sheet_name.rsplit(' ', 1)[0]
        df['sex'] = df['sex'].astype(int)
        df['ID1_CITY'] = df['ID1_CITY'].astype(str).str.zfill(4)
        all_cases.append(df[['ID1_CITY', 'year', 'week', 'sex', 'case_c', 'Disease']])
    return pd.concat(all_cases, ignore_index=True)

def read_population_data(file_path):
    xls = pd.ExcelFile(file_path)
    all_pops = []
    for sheet_name in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name)
        df['ID1_CITY'] = df['ID1_CITY'].astype(str).str.zfill(4)
        df['sex'] = df['sex'].astype(int)
        pop_summary = df.groupby(['ID1_CITY', 'year', 'sex']).agg(pop_total=('pop_c', 'sum')).reset_index()
        all_pops.append(pop_summary)
    return pd.concat(all_pops, ignore_index=True)

df_cases = read_disease_data(file1_path)
df_pop = read_population_data(file2_path)

# --- 步驟 2: 套用同步過濾規則 (核心修正) ---

# 2.1 剔除第 53 週 (與程式 B 同步)
df_cases = df_cases[df_cases['week'] != 53]

# 2.2 只保留在分群表內的鄉鎮 (使用 inner join 達成區域篩選同步)
# 這會自動捨棄那 43 個程式 B 沒算的 ID
df_merged = pd.merge(df_cases, df_region_mapping, on='ID1_CITY', how='inner')

# 2.3 合併人口資料
df_merged = pd.merge(df_merged, df_pop, on=['ID1_CITY', 'year', 'sex'], how='left')

# --- 步驟 3: 性別校正計算 ---

# 建立標準人口權重 (僅基於篩選後的鄉鎮人口，確保比例一致)
std_pop_sex = df_pop[df_pop['ID1_CITY'].isin(valid_ids)].groupby('sex')['pop_total'].sum().reset_index()
std_pop_sex['std_weight'] = std_pop_sex['pop_total'] / std_pop_sex['pop_total'].sum()

# --- 步驟 4: 區域彙總與校正 ---

# 4.1 區域-年-週-性別層級
df_reg_sex = df_merged.groupby(['Region', 'year', 'week', 'sex', 'Disease']).agg(
    case_c_reg=('case_c', 'sum'),
    pop_t_reg=('pop_total', 'sum')
).reset_index()

# 4.2 計算發病率並合併權重
df_reg_sex['rate_sex'] = (df_reg_sex['case_c_reg'] / df_reg_sex['pop_t_reg']) * 1000
df_reg_sex = pd.merge(df_reg_sex, std_pop_sex[['sex', 'std_weight']], on='sex', how='left')
df_reg_sex['weighted_rate'] = df_reg_sex['rate_sex'] * df_reg_sex['std_weight']

# 4.3 最終區域週彙總 (產出與程式 B 欄位一致的加總)
df_final = df_reg_sex.groupby(['Region', 'year', 'week', 'Disease']).agg(
    sex_corrected_incidence=('weighted_rate', 'sum'),
    raw_case_total=('case_c_reg', 'sum'),    # 這裡的總人數應與程式 B 一致
    raw_pop_total=('pop_t_reg', 'sum')       # 這裡的總人口應與程式 B 一致
).reset_index()

df_final['raw_incidence'] = (df_final['raw_case_total'] / df_final['raw_pop_total']) * 1000

# --- 步驟 5: 分疾病輸出 ---
for disease in df_final['Disease'].unique():
    df_dis = df_final[df_final['Disease'] == disease].copy()
    df_dis['raw_incidence'] = df_dis['raw_incidence'].round(3)
    df_dis['sex_corrected_incidence'] = df_dis['sex_corrected_incidence'].round(3)
    
    # 格式化輸出，增加 raw_case_total 方便您與程式 B 核對
    df_dis = df_dis[['Region', 'year', 'week', 'raw_case_total', 'raw_pop_total', 'raw_incidence', 'sex_corrected_incidence']]
    
    file_name = f"{disease.replace(' ', '')}_regional_adjusted.csv"
    df_dis.to_csv(os.path.join(output_dir, file_name), index=False, encoding="utf-8-sig")

print(f"✅ 同步處理完成！資料已排除第 53 週及非分群 ID。")
print(f"請核對 {output_dir} 下的 raw_case_total 是否與程式 B 一致。")