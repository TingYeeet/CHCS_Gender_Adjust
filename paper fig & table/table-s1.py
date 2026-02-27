import pandas as pd
import numpy as np
import os

def main():
    # ================= 參數與路徑設定 =================
    folder_data1 = '../3-2_gender_adjust+pm25_region'
    output_folder = './output'
    os.makedirs(output_folder, exist_ok=True)
    output_file = os.path.join(output_folder, 'Table_S1.csv')
    
    # 區域映射
    region_map = {'高屏':'C1', '雲嘉南':'C2', '苗中彰投':'C3', '北北基桃竹':'C4', '宜花東':'C5'}
    cluster_cols = ['C1', 'C2', 'C3', 'C4', 'C5']

    # 疾病名稱對應與檔案
    disease_files = {
        'Acute sinusitis': '急性Rhinosinusitis_regional_adjusted.csv',
        'Allergic rhinitis': 'Allergicrhinitis_regional_adjusted.csv',
        'Upper respiratory infection (URI)': 'URI_regional_adjusted.csv',
        'Influenza': 'Influenza_regional_adjusted.csv'
    }
    
    final_rows = []

    # ================= 1. 處理原始發生率 =================
    print("正在計算各區 Crude Incidence Rates...")

    for display_name, filename in disease_files.items():
        path = os.path.join(folder_data1, filename)
        if not os.path.exists(path):
            print(f"⚠️ 找不到檔案: {filename}")
            continue
            
        df = pd.read_csv(path)
        df['Cluster'] = df['Region'].map(region_map)
        
        # 原始發生率轉換：每週每千人 -> 每十萬人年 (x100 x52)
        # 這裡使用 raw_incidence 代表 crude rate
        df['Crude_Inc_Rate'] = df['raw_incidence'] * 5200
        
        # 建立該疾病的結果列
        row = {'Disease': display_name}
        
        # 計算各 Cluster 的平均 Crude Rate
        grouped = df.groupby('Cluster')['Crude_Inc_Rate'].mean()
        
        for c in cluster_cols:
            if c in grouped.index:
                row[c] = round(grouped[c], 2)
            else:
                row[c] = "-"
        
        final_rows.append(row)

    # ================= 2. 輸出 CSV =================
    final_df = pd.DataFrame(final_rows)
    # 確保欄位順序正確
    final_df = final_df[['Disease'] + cluster_cols]
    
    final_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    print(f"\n✨ Supplementary Table S1 已生成：{output_file}")
    print("-" * 30)
    print(final_df.to_string(index=False))

if __name__ == "__main__":
    main()