# SMD 做法是計算每對群組之間的最大 SMD (Max Pairwise SMD)
# 如果所有兩兩比較的 SMD 都小於 0.1，通常就認為各組間達到了良好的平衡
# 參考資料: https://vocus.cc/article/68d6524bfd89780001f7fd62

import pandas as pd
import numpy as np
import os

def main():
    # ================= 參數與路徑設定 =================
    folder_data1 = '../3-2_gender_adjust+pm25_region'
    file_pop = '../0-5_各鄉鎮在保人數分布/2016-2019 年各鄉鎮在保人數分布.xlsx'
    file_cluster = '../PM25_cluster_2019.csv'
    output_file = './output/Table1_no_std.csv'
    
    region_map = {'高屏':'C1', '雲嘉南':'C2', '苗中彰投':'C3', '北北基桃竹':'C4', '宜花東':'C5'}
    cluster_id_map = {1: 'C1', 2: 'C2', 3: 'C3', 4: 'C4', 5: 'C5'}
    cluster_cols = ['C1', 'C2', 'C3', 'C4', 'C5']

    disease_files = {
        'Acute sinusitis incidence (per 100,000 PY)*': '急性Rhinosinusitis_regional_adjusted.csv',
        'Allergic rhinitis incidence (per 100,000 PY)*': 'Allergicrhinitis_regional_adjusted.csv',
        'Upper respiratory infection (URI) incidence (per 100,000 PY)*': 'URI_regional_adjusted.csv',
        'Influenza incidence (per 100,000 PY)*': 'Influenza_regional_adjusted.csv'
    }
    
    stats = {key: {} for key in list(disease_files.keys()) + ['Weekly PM2.5 mean (µg/m³)', 'Weekly PM2.5 SD', 'Mean age, years (SD)', 'Male, %']}

    # ================= 1. 處理發生率與 PM2.5 (Data 1) =================
    for var_name, filename in disease_files.items():
        path = os.path.join(folder_data1, filename)
        if not os.path.exists(path): continue
            
        df = pd.read_csv(path)
        df['Cluster'] = df['Region'].map(region_map)
        # 轉換率：每週每千人 -> 每十萬人年 (x100 x52)
        df['Inc_Rate'] = df['raw_incidence'] * 5200
        
        for c in cluster_cols:
            group_data = df[df['Cluster'] == c]
            if not group_data.empty:
                stats[var_name][c] = (group_data['Inc_Rate'].mean(), group_data['Inc_Rate'].std())
                # PM2.5 數據在任一檔案中皆相同，只需抓取一次
                if 'Weekly PM2.5 mean (µg/m³)' not in stats or c not in stats['Weekly PM2.5 mean (µg/m³)']:
                    stats['Weekly PM2.5 mean (µg/m³)'][c] = (group_data['pm2.5'].mean(), group_data['pm2.5'].std())
                    stats['Weekly PM2.5 SD'][c] = (group_data['pm2.5'].std(), 0)

    # ================= 2. 處理人口學特徵 (Data 2 & 3) =================
    if os.path.exists(file_pop) and os.path.exists(file_cluster):
        df_c_map = pd.read_csv(file_cluster)
        df_c_map['C_Label'] = df_c_map['cluster'].map(cluster_id_map)
        
        xls = pd.ExcelFile(file_pop)
        df_pop = pd.concat([xls.parse(s) for s in xls.sheet_names])
        df_merged = pd.merge(df_pop, df_c_map, left_on='ID1_CITY', right_on='ID', how='inner')
        
        # --- 年齡映射 ---
        age_map_dict = {1: 19.5, 2: 49.5, 3: 70.0}
        df_merged['age_mid'] = df_merged['age_gp'].map(age_map_dict)
        
        for c in cluster_cols:
            sub = df_merged[df_merged['C_Label'] == c]
            if not sub.empty:
                w_mean = np.average(sub['age_mid'], weights=sub['pop_c'])
                w_var = np.average((sub['age_mid'] - w_mean)**2, weights=sub['pop_c'])
                stats['Mean age, years (SD)'][c] = (w_mean, np.sqrt(w_var))
                
                male_ratio = sub[sub['sex'] == 1]['pop_c'].sum() / sub['pop_c'].sum()
                stats['Male, %'][c] = (male_ratio * 100, 0)

    # ================= 3. 計算 Max Pairwise SMD 並輸出 =================
    rows = []
    row_order = ['Mean age, years (SD)', 'Male, %'] + list(disease_files.keys()) + ['Weekly PM2.5 mean (µg/m³)', 'Weekly PM2.5 SD']
    
    for var in row_order:
        res = {'Variable': var}
        means, sds = [], []
        
        for c in cluster_cols:
            m, s = stats[var].get(c, (np.nan, np.nan))
            means.append(m); sds.append(s)
            
            # --- 修改格式化邏輯 ---
            if pd.isna(m):
                res[c] = "-"
            elif var == 'Mean age, years (SD)':
                res[c] = f"{m:.2f} ({s:.2f})"  # 只有年齡保留括弧 SD
            elif var == 'Male, %':
                res[c] = f"{m:.1f}"            # 性別顯示一位小數，無括弧
            else:
                # 包含發生率、PM2.5 mean 與 PM2.5 SD，均只顯示數值，移除括弧
                res[c] = f"{m:.2f}"
        
        # 計算 SMD (Max Pairwise)
        if var != 'Weekly PM2.5 SD':
            smd_list = []
            for i in range(5):
                for j in range(i+1, 5):
                    m1, s1, m2, s2 = means[i], sds[i], means[j], sds[j]
                    if pd.isna(m1) or pd.isna(m2): continue
                    if var == 'Male, %':
                        p1, p2 = m1/100, m2/100
                        sd_p = np.sqrt((p1*(1-p1) + p2*(1-p2)) / 2)
                        smd_list.append(abs(p1-p2)/sd_p if sd_p > 0 else 0)
                    else:
                        sd_pool = np.sqrt((s1**2 + s2**2) / 2)
                        smd_list.append(abs(m1-m2)/sd_pool if sd_pool > 0 else 0)
            res['SMD'] = f"{max(smd_list):.3f}" if smd_list else ""
        else:
            res['SMD'] = "" # SD 行不重複計算 SMD
        rows.append(res)

    pd.DataFrame(rows).to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"表格已生成: {output_file}")

if __name__ == "__main__":
    main()