# 疑慮: 要怎麼combine?
# 目前: 將四個疾病的資料合併後，依地區、年份、週數進做 Groupby，PM2.5、就診率取平均

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import r2_score
import warnings

warnings.filterwarnings('ignore')

# 目標疾病檔案清單
DISEASE_FILES = [
    'Influenza_regional_adjusted.csv',
    'Allergicrhinitis_regional_adjusted.csv',
    '急性Rhinosinusitis_regional_adjusted.csv',
    'URI_regional_adjusted.csv'
]

def find_slope_midpoint_thresholds(x_dense, slope_values, fallback_ratio=0.2):
    """
    使用斜率區間中位法找出兩個門檻 (保留您的原始邏輯)
    """
    s_max = np.max(slope_values)
    s_min = np.min(slope_values)
    
    s_cutoff = (s_max + s_min) / 2
    diff = slope_values - s_cutoff
    sign_changes = np.diff(np.sign(diff))
    crossing_indices = np.where(sign_changes != 0)[0]
    
    boundary_margin = len(x_dense) // 20
    crossing_indices = crossing_indices[
        (crossing_indices > boundary_margin) & 
        (crossing_indices < len(x_dense) - boundary_margin)
    ]
    
    if len(crossing_indices) >= 2:
        return x_dense[crossing_indices[0]], x_dense[crossing_indices[-1]], s_cutoff
    
    # 備用方法
    s_cutoff_fallback = s_min + fallback_ratio * (s_max - s_min)
    diff = slope_values - s_cutoff_fallback
    sign_changes = np.diff(np.sign(diff))
    crossing_indices = np.where(sign_changes != 0)[0]
    crossing_indices = crossing_indices[
        (crossing_indices > boundary_margin) & 
        (crossing_indices < len(x_dense) - boundary_margin)
    ]
    
    if len(crossing_indices) >= 2:
        return x_dense[crossing_indices[0]], x_dense[crossing_indices[-1]], s_cutoff_fallback
    
    if len(crossing_indices) == 1:
        return x_dense[crossing_indices[0]], None, s_cutoff_fallback
    
    return None, None, s_cutoff

def generate_figure_6(data_path, output_path):
    """
    合併四種疾病資料，繪製 Pooled Figure 6
    """
    all_dfs = []
    
    # 1. 讀取所有檔案並統一欄位名稱
    for file_name in DISEASE_FILES:
        file_path = os.path.join(data_path, file_name)
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            # 統一轉小寫以防欄位名稱大小寫不一致 (e.g., Region vs region)
            df.columns = [c.lower() for c in df.columns]
            all_dfs.append(df)
        else:
            print(f"⚠️ 找不到檔案: {file_path}")

    if not all_dfs:
        print("❌ 找不到任何資料檔案，程式中止。")
        return

    # 2. 資料彙總 (Pooling)
    # 將四個疾病的資料合併後，依照地區、年份、週數進行 Groupby
    # pm2.5 取平均 (同一個時空下 pm2.5 是一樣的)，就診率取加總
    combined_df = pd.concat(all_dfs, ignore_index=True)
    pooled_df = combined_df.groupby(['region', 'year', 'week']).agg({
        'pm2.5': 'mean',
        'sex_corrected_incidence': 'sum'
    }).reset_index()
    
    print("✅ 已完成資料彙總 (Pooled Data)")

    # 3. 準備迴歸分析的 X 與 Y
    x = pooled_df['pm2.5'].values
    y = pooled_df['sex_corrected_incidence'].values
    
    mask = ~(np.isnan(x) | np.isnan(y))
    x = x[mask]
    y = y[mask]
    
    sorted_indices = np.argsort(x)
    x_sorted = x[sorted_indices]
    y_sorted = y[sorted_indices]
    
    # 4. 三次多項式擬合 (Cubic Polynomial Fit)
    coeffs = np.polyfit(x_sorted, y_sorted, 3)
    poly_func = np.poly1d(coeffs)
    y_pred = poly_func(x_sorted)
    
    x_dense = np.linspace(x_sorted.min(), x_sorted.max(), 1000)
    y_dense = poly_func(x_dense)
    
    # 計算一階導數找斜率
    slope_values = 3*coeffs[0]*x_dense**2 + 2*coeffs[1]*x_dense + coeffs[2]
    
    # 找出 T1, T2 門檻
    t1, t2, _ = find_slope_midpoint_thresholds(x_dense, slope_values)
    r2 = r2_score(y_sorted, y_pred)

    # 5. 繪製單一張圖表
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 散點與擬合線
    ax.scatter(x_sorted, y_sorted, color='lightblue', alpha=0.5, s=20, label='Pooled Actual Data')
    ax.plot(x_dense, y_dense, 'r-', linewidth=2.5, label='Cubic Fit')
    
    # 標註背景區域與轉折點
    if t1 and t2:
        ax.axvspan(x_dense.min(), t1, color='#FFE5E5', alpha=0.4, label='Hypersensitive')
        ax.axvspan(t1, t2, color='#E5F5E5', alpha=0.5, label='Adaptation')
        ax.axvspan(t2, x_dense.max(), color='#FFE5E5', alpha=0.4, label='Overload')
        
        ax.axvline(x=t1, color='black', linestyle='--', alpha=0.8, linewidth=1.5)
        ax.axvline(x=t2, color='black', linestyle='--', alpha=0.8, linewidth=1.5)
        
        ax.text(t1, ax.get_ylim()[1]*0.85, f'T1={t1:.1f}', rotation=90, ha='right', fontsize=11)
        ax.text(t2, ax.get_ylim()[1]*0.85, f'T2={t2:.1f}', rotation=90, ha='right', fontsize=11)

    # 標題與排版
    ax.set_title(f'Nonlinear exposure–response pattern for pooled upper airway diseases (R²={r2:.3f})', 
                 fontsize=14)
    ax.set_xlabel('PM2.5 (μg/m³)', fontsize=12)
    ax.set_ylabel('Pooled Adjusted Incidence (‰)', fontsize=12)
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    out_name = 'Figure6.png'
    plt.savefig(os.path.join(output_path, out_name), dpi=300)
    plt.close()
    print(f"✅ Figure 6 已生成並儲存至: {os.path.join(output_path, out_name)}")

if __name__ == "__main__":
    DATA_PATH = "../3-2_gender_adjust+pm25_region"
    OUTPUT_PATH = "./output"
    
    if not os.path.exists(OUTPUT_PATH):
        os.makedirs(OUTPUT_PATH)
        print(f"建立目錄: {OUTPUT_PATH}")

    print("=" * 60)
    print("生成 Figure 6 - Pooled Upper Airway Diseases Analysis")
    print("=" * 60)
    
    generate_figure_6(DATA_PATH, OUTPUT_PATH)
    
    print("\n" + "=" * 60)
    print("分析完成！")