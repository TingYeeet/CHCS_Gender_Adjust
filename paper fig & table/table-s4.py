import pandas as pd
import numpy as np
import os
from sklearn.metrics import r2_score
import warnings

warnings.filterwarnings('ignore')

# === 參數設定 ===
data_path = "../3-2_gender_adjust+pm25_region"
output_folder = "./output/"
os.makedirs(output_folder, exist_ok=True)
output_file = os.path.join(output_folder, "Table_S4.csv")

# 疾病映射 (與 CSV 檔名對應)
TARGET_DISEASES = {
    'Acute sinusitis': '急性Rhinosinusitis_regional_adjusted.csv',
    'Allergic rhinitis': 'Allergicrhinitis_regional_adjusted.csv',
    'Upper respiratory infection (URI)': 'URI_regional_adjusted.csv',
    'Influenza': 'Influenza_regional_adjusted.csv'
}

def get_adjusted_r2(y_true, y_pred, n, k):
    """計算 Adjusted R2"""
    r2 = r2_score(y_true, y_pred)
    return 1 - (1 - r2) * (n - 1) / (n - k - 1)

def find_slope_midpoint_thresholds(x_dense, slope_values, fallback_ratio=0.2):
    """使用斜率區間中位法找出兩個門檻"""
    s_max = np.max(slope_values)
    s_min = np.min(slope_values)
    s_cutoff = (s_max + s_min) / 2
    
    diff = slope_values - s_cutoff
    sign_changes = np.diff(np.sign(diff))
    crossing_indices = np.where(sign_changes != 0)[0]
    
    boundary_margin = len(x_dense) // 20
    crossing_indices = crossing_indices[(crossing_indices > boundary_margin) & (crossing_indices < len(x_dense) - boundary_margin)]
    
    if len(crossing_indices) >= 2:
        return x_dense[crossing_indices[0]], x_dense[crossing_indices[-1]]
    
    # 備用邏輯
    s_cutoff_fb = s_min + fallback_ratio * (s_max - s_min)
    diff = slope_values - s_cutoff_fb
    sign_changes = np.diff(np.sign(diff))
    crossing_indices = np.where(sign_changes != 0)[0]
    crossing_indices = crossing_indices[(crossing_indices > boundary_margin) & (crossing_indices < len(x_dense) - boundary_margin)]
    
    if len(crossing_indices) >= 2:
        return x_dense[crossing_indices[0]], x_dense[crossing_indices[-1]]
    elif len(crossing_indices) == 1:
        return x_dense[crossing_indices[0]], None
    return None, None

def analyze_cubic_stats(df, disease_name):
    """僅執行三次回歸分析並提取 S4 所需欄位"""
    df.columns = [c.lower() for c in df.columns]
    x = df['pm2.5'].values
    y = df['sex_corrected_incidence'].values
    
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = len(x)
    
    if n < 10: return None

    # 三次回歸 (Cubic)
    cub_coeffs = np.polyfit(x, y, 3)
    a, b, c, d = cub_coeffs
    y_pred_cub = np.poly1d(cub_coeffs)(x)
    adj_r2_cub = get_adjusted_r2(y, y_pred_cub, n, k=3)

    # 門檻值分析
    x_dense = np.linspace(x.min(), x.max(), 1000)
    slope_values = 3*a*x_dense**2 + 2*b*x_dense + c
    t1, t2 = find_slope_midpoint_thresholds(x_dense, slope_values)

    return {
        'Disease': disease_name,
        'Lower threshold (µg/m³)': round(t1, 2) if t1 else "-",
        'Upper threshold (µg/m³)': round(t2, 2) if t2 else "-",
        'Cubic Adjusted R²': round(adj_r2_cub, 4)
    }

# === 執行分析 ===
results = []

# 個別疾病分析 (按照要求不包含 Pooled 以符合 S4 簡潔格式)
for disease, filename in TARGET_DISEASES.items():
    file_path = os.path.join(data_path, filename)
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        res = analyze_cubic_stats(df, disease)
        if res: results.append(res)

# === 輸出 CSV ===
final_df = pd.DataFrame(results)

# 確保欄位順序正確
final_df = final_df[['Disease', 'Lower threshold (µg/m³)', 'Upper threshold (µg/m³)', 'Cubic Adjusted R²']]

final_df.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"✅ Supplementary Table S4 分析完成！")
print(f"檔案已儲存至: {output_file}")
print("-" * 40)
print(final_df.to_string(index=False))