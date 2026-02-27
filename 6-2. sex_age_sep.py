import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# === 1. 設定與路徑 ===
pop_file = './0-5_各鄉鎮在保人數分布/2016-2019 年各鄉鎮在保人數分布.xlsx'
cluster_file = 'PM25_cluster_2019.csv'
output_dir = './6-2_sex_age_sep'
os.makedirs(output_dir, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

region_map = {1: '高屏', 2: '雲嘉南', 3: '苗中彰投', 4: '北北基桃竹', 5: '宜花東'}
target_regions = ['高屏', '雲嘉南', '苗中彰投', '北北基桃竹', '宜花東']
years = ['2016', '2017', '2018', '2019']

# 顏色與標籤設定
sex_colors = {0: '#DD8452', 1: '#4C72B0'} 
sex_labels = {0: '0: 女性', 1: '1: 男性'}

age_colors = {1: '#8ECAE6', 2: '#219EBC', 3: '#023047'}
age_labels = {1: '1: 0-29', 2: '2: 30-64', 3: '3: 65-  '}

# === 2. 整合四年數據 ===
df_cluster = pd.read_csv(cluster_file)
df_cluster['ID1_CITY'] = df_cluster['ID'].astype(str).str.zfill(4)
df_cluster['Region'] = df_cluster['cluster'].map(region_map)

all_years_data = []
for year in years:
    df_pop = pd.read_excel(pop_file, sheet_name=year)
    df_pop['ID1_CITY'] = df_pop['ID1_CITY'].astype(str).str.zfill(4)
    df_m = pd.merge(df_pop, df_cluster[['ID1_CITY', 'Region']], on='ID1_CITY')
    df_m['Year'] = year
    all_years_data.append(df_m)

df_all = pd.concat(all_years_data, ignore_index=True)

# === 3. 繪圖函式：百分比堆疊圖 ===
def draw_stacked_bar(df_all, category_col, color_dict, label_dict, title, legend_title, filename):
    fig, axes = plt.subplots(1, 5, figsize=(25, 9), sharey=True)
    fig.suptitle(title, fontsize=24, fontweight='bold', y=1.02)
    
    handles = [] # 用於收集圖例控制項
    labels = []  # 用於收集圖例標籤

    for i, reg in enumerate(target_regions):
        ax = axes[i]
        reg_df = df_all[df_all['Region'] == reg]
        
        # 建立透視表
        pivot_df = reg_df.groupby(['Year', category_col])['pop_c'].sum().unstack(fill_value=0)
        total_per_year = pivot_df.sum(axis=1)
        
        bottom = np.zeros(len(years))
        for cat in pivot_df.columns:
            heights = pivot_df[cat].values
            pcts = (heights / total_per_year.values) * 100
            
            # 畫長條
            bar = ax.bar(years, heights, bottom=bottom, color=color_dict[cat], 
                         edgecolor='white', width=0.7)
            
            # 僅從第一個子圖收集圖例資訊
            if i == 0:
                handles.append(bar)
                labels.append(label_dict[cat])
            
            # 標註內部百分比
            for j, (h, p) in enumerate(zip(heights, pcts)):
                if p > 3: 
                    ax.text(j, bottom[j] + h/2, f'{p:.1f}%', 
                            ha='center', va='center', color='white', fontsize=11, fontweight='bold')
            bottom += heights

        # 標註頂部總人數
        for j, total in enumerate(total_per_year):
            ax.text(j, total + (total_per_year.max() * 0.01), f'{int(total):,}', 
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

        ax.set_title(f'Cluster: {reg}', fontsize=18, fontweight='bold', pad=15)
        ax.set_xlabel('年份', fontsize=14)
        if i == 0: ax.set_ylabel('在保總人數', fontsize=14)
        ax.grid(axis='y', linestyle='--', alpha=0.3)

    # 在畫布右上角添加圖例
    fig.legend(handles[::-1], labels[::-1], loc='upper right', bbox_to_anchor=(0.98, 0.95), 
               fontsize=14, title=legend_title, title_fontsize=16)

    plt.tight_layout(rect=[0, 0, 0.92, 1]) # 留出空間給圖例
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()

# === 4. 執行輸出 ===

# 圖 A: 性別堆疊分佈圖
draw_stacked_bar(
    df_all, 'sex', sex_colors, sex_labels,
    '2016-2019 各區域性別人口結構分析', 
    'sex_label',
    'Population_Sex_Stacked.png'
)

# 圖 B: 年齡層堆疊分佈圖
draw_stacked_bar(
    df_all, 'age_gp', age_colors, age_labels,
    '2016-2019 各區域年齡組別結構分析', 
    'age_gp',
    'Population_Age_Stacked.png'
)

print(f"✅ 處理完成！圖表已輸出至資料夾：{output_dir}")