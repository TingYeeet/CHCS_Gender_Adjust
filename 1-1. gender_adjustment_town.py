import pandas as pd
import numpy as np
import os

# 確保輸出目錄存在
output_dir = "./1-111_gender_adjustment_town"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 假設檔案路徑
file1_path = './0-4_每週呼吸道疾病就醫人數/2016-2019 年每週呼吸道疾病就醫人數.xlsx'
file2_path = './0-5_各鄉鎮在保人數分布/2016-2019 年各鄉鎮在保人數分布.xlsx'

# --- 步驟 1: 讀取與清理數據 ---

## 1.1 讀取疾病就醫人數 (檔案 1)
def read_disease_data(file_path):
    """讀取所有工作表中的疾病就醫人數，並合併成一個 DataFrame。"""
    # 獲取所有工作表名稱
    xls = pd.ExcelFile(file_path)
    sheet_names = xls.sheet_names
    
    all_cases = []
    
    for sheet_name in sheet_names:
        df = pd.read_excel(xls, sheet_name)
        # 從工作表名稱中提取疾病名稱 (假設格式：Disease Name Year)
        disease_name = sheet_name.rsplit(' ', 1)[0] 
        df['Disease'] = disease_name
        
        # 確保關鍵欄位為標準格式
        df['sex'] = df['sex'].astype(int) 
        df['ID1_CITY'] = df['ID1_CITY'].astype(str).str.zfill(4) # 標準化 ID 格式 (例如 101 -> 0101)
        
        all_cases.append(df[['ID1_CITY', 'year', 'week', 'sex', 'case_c', 'Disease']])
    
    return pd.concat(all_cases, ignore_index=True)

df_cases = read_disease_data(file1_path)

## 1.2 讀取在保人口數據 (檔案 2)
def read_population_data(file_path):
    """讀取所有年份的在保人口數據。"""
    xls = pd.ExcelFile(file_path)
    sheet_names = xls.sheet_names
    
    all_pops = []
    
    for sheet_name in sheet_names:
        df = pd.read_excel(xls, sheet_name)
        
        # 確保關鍵欄位為標準格式
        df['sex'] = df['sex'].astype(int)
        df['ID1_CITY'] = df['ID1_CITY'].astype(str).str.zfill(4)
        
        # 我們需要的是每個鄉鎮/年/性別的總人口，忽略 age_gp 進行彙總
        pop_summary = df.groupby(['ID1_CITY', 'year', 'sex']).agg(
            pop_total=('pop_c', 'sum'),
            C_NAME=('C_NAME', 'first') # 保留鄉鎮名稱
        ).reset_index()
        
        all_pops.append(pop_summary)
        
    return pd.concat(all_pops, ignore_index=True)

df_pop = read_population_data(file2_path)


# --- 步驟 2: 合併數據與計算原始發病率 (分性別、分鄉鎮) ---

# 將疾病數據與人口數據合併 (以 ID1_CITY, year, sex 為鍵)
df_merged = pd.merge(
    df_cases, 
    df_pop, 
    on=['ID1_CITY', 'year', 'sex'], 
    how='left'
)

# 計算週級別、性別、鄉鎮的原始發病率 (以千分之幾計算)
df_merged['raw_incidence_per_sex_per_week'] = (
    df_merged['case_c'] / df_merged['pop_total']
) * 1000


# --- 步驟 3: 性別校正 (使用直接標準化法) ---

## 3.1 確定標準人口的性別結構
# 使用所有鄉鎮、所有年份的**總人口數**作為標準人口 (Standard Population)
standard_pop_sex_structure = df_pop.groupby('sex')['pop_total'].sum().reset_index()
standard_pop_sex_structure.rename(columns={'pop_total': 'std_pop_count'}, inplace=True)

# 計算標準人口中各性別的比例 (用於加權)
total_std_pop = standard_pop_sex_structure['std_pop_count'].sum()
standard_pop_sex_structure['std_weight'] = (
    standard_pop_sex_structure['std_pop_count'] / total_std_pop
)

# 為了後續合併，將標準權重加回到合併的數據框中
df_merged = pd.merge(
    df_merged,
    standard_pop_sex_structure[['sex', 'std_weight']],
    on='sex',
    how='left'
)

## 3.2 應用直接標準化法
# 核心計算：每週、每個疾病、每個鄉鎮的校正發病率
df_merged['weighted_incidence'] = (
    df_merged['raw_incidence_per_sex_per_week'] * df_merged['std_weight']
)

# 依據 ID1_CITY, year, week, Disease 分組
df_corrected = df_merged.groupby(['ID1_CITY', 'C_NAME', 'year', 'week', 'Disease']).agg(
    # 1. 性別校正後的週發病率 (加權發病率之和)
    sex_corrected_incidence=('weighted_incidence', 'sum'),
    
    # 2. 原始未校正發病率的分子：該組別的總就醫人數 (即 raw_case)
    raw_case=('case_c', 'sum'),
    
    # 3. 原始未校正發病率的分母：該組別的總人口數 (即 raw_pop)
    raw_pop=('pop_total', 'sum')
).reset_index()

# 計算未校正的總發病率
df_corrected['raw_incidence'] = (
    df_corrected['raw_case'] / df_corrected['raw_pop']
) * 1000

# 選擇最終結果欄位，加入 raw_case 與 raw_pop
df_final_result = df_corrected[[
    'ID1_CITY', 
    'C_NAME',
    'year', 
    'week', 
    'Disease', 
    'raw_case',
    'raw_pop',
    'raw_incidence', 
    'sex_corrected_incidence'
]].copy()


# --- 步驟 4: 按疾病分類，四捨五入並輸出 CSV ---

print(f"### 1. 性別校正後的發生率結果 (直接標準化法, 鄉鎮週級別) ###")
print(f"總共處理 {len(df_final_result)} 筆資料，將按疾病分類輸出至資料夾：{output_dir}")

# 四捨五入數值欄位
df_final_result['raw_incidence'] = df_final_result['raw_incidence'].round(3)
df_final_result['sex_corrected_incidence'] = df_final_result['sex_corrected_incidence'].round(3)
# 確保人數為整數格式
df_final_result['raw_case'] = df_final_result['raw_case'].fillna(0).astype(int)
df_final_result['raw_pop'] = df_final_result['raw_pop'].fillna(0).astype(int)

# 取得所有疾病名稱
diseases = df_final_result['Disease'].unique()

for disease in diseases:
    df_disease = df_final_result[df_final_result['Disease'] == disease]

    # 移除 'Disease' 欄位，輸出要求的欄位順序
    df_disease = df_disease.drop(columns=['Disease'])
    
    safe_disease_name = disease.replace(' ', '').replace('/', '')
    output_filename = os.path.join(output_dir, f"{safe_disease_name}_adjusted.csv")
    
    # 輸出 CSV
    df_disease.to_csv(output_filename, index=False, encoding="utf-8-sig")
    print(f"✅ 成功輸出檔案：{output_filename} (共 {len(df_disease)} 筆資料)")

print("\n--- 輸出完成 ---")
print("範例資料 (Allergic rhinitis, 前 5 筆):")
print(df_final_result[df_final_result['Disease'] == 'Allergic rhinitis'].head())