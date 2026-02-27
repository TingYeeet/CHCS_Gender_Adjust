import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# === 1. 設定路徑與檔案名稱 ===
input_folder = "./5_statistic"
output_folder = "./5-2_plot_diff"
os.makedirs(output_folder, exist_ok=True)

# 檔案清單與對應標籤
files = {
    "Town (Raw)": "town_raw_stats.csv",
    "Town (Sex-Adj)": "town_sex_adjusted_stats.csv",
    "Region (Raw)": "region_raw_stats.csv",
    "Region (Sex-Adj)": "region_sex_adjusted_stats.csv"
}

# 疾病分組定義
upper_respiratory = ["URI", "急性Rhinosinusitis", "Allergicrhinitis", "Influenza"]
lower_respiratory = ["急性Bronchitis", "慢性Bronchitis", "Pneumonia", "氣喘"]

# 設定中文字體
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Microsoft YaHei', 'STHeiti']
plt.rcParams['axes.unicode_minus'] = False

# === 2. 讀取並整合資料 ===
all_data = []

for label, filename in files.items():
    file_path = os.path.join(input_folder, filename)
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        
        # 清理疾病名稱，統一比對基準
        df['疾病名稱'] = df['疾病名稱'].str.replace('_regional', '', regex=False)\
                                     .str.replace('_adjusted', '', regex=False)\
                                     .str.strip()
        
        df['分析情境'] = label
        all_data.append(df[['疾病名稱', '相關係數(r)', '分析情境']])

df_plot = pd.concat(all_data, ignore_index=True)

# === 3. 定義繪圖函數 ===
def plot_respiratory_group(disease_list, title_name, file_suffix):
    # 過濾屬於該組的疾病
    group_df = df_plot[df_plot['疾病名稱'].isin(disease_list)].copy()
    
    if group_df.empty:
        print(f"⚠️ {title_name} 分組中沒有匹配的資料，請檢查名稱是否一致。")
        return

    plt.figure(figsize=(12, 7))
    sns.set_theme(style="whitegrid", font='Microsoft JhengHei')
    
    # 繪製分組長條圖
    ax = sns.barplot(
        data=group_df, 
        x='疾病名稱', 
        y='相關係數(r)', 
        hue='分析情境',
        order=disease_list, # 依據傳入的清單順序排列
        palette="viridis"
    )

    plt.axhline(0, color='black', linewidth=0.8, linestyle='-')
    plt.title(f'PM2.5 與{title_name}就診率相關性分析', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('Pearson 相關係數 (r)', fontsize=12)
    plt.xlabel('疾病名稱', fontsize=12)
    
    # 動態調整 Y 軸範圍
    ymin, ymax = group_df['相關係數(r)'].min(), group_df['相關係數(r)'].max()
    plt.ylim(ymin - 0.1, ymax + 0.1)

    # 加入數值標籤
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', padding=3, fontsize=9)

    plt.legend(title='分析情境', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    save_path = os.path.join(output_folder, f"correlation_comparison_{file_suffix}.png")
    plt.savefig(save_path, dpi=300)
    print(f"📊 已儲存：{save_path}")

# === 4. 執行繪圖 ===
plot_respiratory_group(upper_respiratory, "上呼吸道疾病", "upper")
plot_respiratory_group(lower_respiratory, "下呼吸道疾病", "lower")

print("\n🎯 分組比較圖表處理完畢！")