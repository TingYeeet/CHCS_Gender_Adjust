import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import r2_score
import warnings

warnings.filterwarnings('ignore')

# 目標疾病與對應檔案
TARGET_DISEASES = {
    'Acute sinusitis': '急性Rhinosinusitis_regional_adjusted.csv',
    'Allergic rhinitis': 'Allergicrhinitis_regional_adjusted.csv',
    'Upper respiratory infection (URI)': 'URI_regional_adjusted.csv',
    'Influenza': 'Influenza_regional_adjusted.csv'
}

def find_slope_midpoint_thresholds(x_dense, slope_values, fallback_ratio=0.2):
    """
    使用斜率區間中位法找出兩個門檻 (完全保留您的原始邏輯)
    """
    s_max = np.max(slope_values)
    s_min = np.min(slope_values)
    
    # 主方法：使用中位值
    s_cutoff = (s_max + s_min) / 2
    
    # 找出 slope = s_cutoff 的交點
    diff = slope_values - s_cutoff
    sign_changes = np.diff(np.sign(diff))
    crossing_indices = np.where(sign_changes != 0)[0]
    
    # 過濾邊界
    boundary_margin = len(x_dense) // 20
    crossing_indices = crossing_indices[
        (crossing_indices > boundary_margin) & 
        (crossing_indices < len(x_dense) - boundary_margin)
    ]
    
    if len(crossing_indices) >= 2:
        t1_idx = crossing_indices[0]
        t2_idx = crossing_indices[-1]
        t1 = x_dense[t1_idx]
        t2 = x_dense[t2_idx]
        return t1, t2, s_cutoff
    
    # 備用方法：降低切線標準
    s_cutoff_fallback = s_min + fallback_ratio * (s_max - s_min)
    diff = slope_values - s_cutoff_fallback
    sign_changes = np.diff(np.sign(diff))
    crossing_indices = np.where(sign_changes != 0)[0]
    
    crossing_indices = crossing_indices[
        (crossing_indices > boundary_margin) & 
        (crossing_indices < len(x_dense) - boundary_margin)
    ]
    
    if len(crossing_indices) >= 2:
        t1_idx = crossing_indices[0]
        t2_idx = crossing_indices[-1]
        t1 = x_dense[t1_idx]
        t2 = x_dense[t2_idx]
        return t1, t2, s_cutoff_fallback
    
    if len(crossing_indices) == 1:
        return x_dense[crossing_indices[0]], None, s_cutoff_fallback
    
    return None, None, s_cutoff

def analyze_disease_slope_midpoint(df, disease_name):
    """
    對全台數據執行斜率區間中位法分析 (保留您的原始擬合邏輯)
    """
    try:
        df.columns = [c.lower() for c in df.columns]
        
        x = df['pm2.5'].values
        y = df['sex_corrected_incidence'].values
        
        mask = ~(np.isnan(x) | np.isnan(y))
        x = x[mask]
        y = y[mask]
        
        if len(x) < 20:
            return None
        
        sorted_indices = np.argsort(x)
        x_sorted = x[sorted_indices]
        y_sorted = y[sorted_indices]
        
        # 1. 三次多項式擬合
        coeffs = np.polyfit(x_sorted, y_sorted, 3)
        a, b, c, d = coeffs
        poly_func = np.poly1d(coeffs)
        y_pred = poly_func(x_sorted)
        
        # 2. 生成密集點
        x_dense = np.linspace(x_sorted.min(), x_sorted.max(), 1000)
        y_dense = poly_func(x_dense)
        
        # 3. 計算一階導數
        slope_values = 3*a*x_dense**2 + 2*b*x_dense + c
        
        # 4. 找出門檻
        threshold_1, threshold_2, s_cutoff = find_slope_midpoint_thresholds(x_dense, slope_values)
        
        # 5. 計算 R²
        r2 = r2_score(y_sorted, y_pred)
        
        return {
            'disease': disease_name,
            'R2': r2,
            'Threshold_1': threshold_1,
            'Threshold_2': threshold_2,
            'x_sorted': x_sorted,
            'y_sorted': y_sorted,
            'x_dense': x_dense,
            'y_dense': y_dense
        }
    except Exception as e:
        print(f"  Error analyzing {disease_name}: {e}")
        return None

def plot_figure_6_subplots(data_path, output_path):
    """
    生成 Figure 6 的 2x2 子圖並存檔
    """
    # 建立 2x2 的畫布
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for i, (disease_name, disease_file) in enumerate(TARGET_DISEASES.items()):
        ax = axes[i]
        file_path = os.path.join(data_path, disease_file)
        
        if not os.path.exists(file_path):
            print(f"⚠️ 找不到檔案: {file_path}")
            ax.text(0.5, 0.5, f"Missing File:\n{disease_file}", ha='center')
            continue
            
        print(f"正在分析疾病: {disease_name}...")
        df = pd.read_csv(file_path)
        result = analyze_disease_slope_midpoint(df, disease_name)
        
        if result is None:
            continue
        
        # ==========================================
        # 還原您原始程式的圖表樣式
        # ==========================================
        ax.scatter(result['x_sorted'], result['y_sorted'], color='lightblue', alpha=0.5, s=20, label='Actual Data')
        ax.plot(result['x_dense'], result['y_dense'], 'r-', linewidth=2, label='Cubic Fit')
        
        t1, t2 = result['Threshold_1'], result['Threshold_2']
        if t1 and t2:
            ax.axvspan(result['x_dense'].min(), t1, color='#FFE5E5', alpha=0.3, label='Hypersensitive')
            ax.axvspan(t1, t2, color='#E5F5E5', alpha=0.4, label='Adaptation')
            ax.axvspan(t2, result['x_dense'].max(), color='#FFE5E5', alpha=0.3, label='Overload')
            ax.axvline(x=t1, color='black', linestyle='--', alpha=0.7)
            ax.axvline(x=t2, color='black', linestyle='--', alpha=0.7)
            
            # 垂直文字標註 (跟原本的程式一樣 rotation=90)
            ax.text(t1, ax.get_ylim()[1]*0.85, f'T1={t1:.1f}', rotation=90, ha='right')
            ax.text(t2, ax.get_ylim()[1]*0.85, f'T2={t2:.1f}', rotation=90, ha='right')

        # 標題與標籤 (維持原本包含 R² 的設計)
        ax.set_title(f'{disease_name} (R²={result["R2"]:.3f})')
        ax.set_xlabel('PM2.5 (μg/m³)')
        ax.set_ylabel('Incidence (‰)')
        ax.legend(loc='best', fontsize=8)
    
    # 增加 Figure 6 大標題
    fig.suptitle('Nonlinear exposure–response pattern for pooled upper airway diseases', fontsize=16, y=0.95)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    out_name = 'Figure_S2.png'
    plt.savefig(os.path.join(output_path, out_name), dpi=300)
    plt.close()
    print(f"  ✅ 已生成 Figure S2 組合圖: {out_name}")

def main():
    """主程式執行區"""
    data_path = "../3-2_gender_adjust+pm25_region"
    output_path = "./output"
    
    if not os.path.exists(output_path):
        os.makedirs(output_path)
        print(f"建立目錄: {output_path}")

    print("=" * 60)
    print("PM2.5 Slope Mid-point Threshold Analysis - 2x2 Subplots")
    print("=" * 60)
    
    plot_figure_6_subplots(data_path, output_path)
    
    print("\n" + "=" * 60)
    print("分析完成！請檢查輸出資料夾。")

if __name__ == "__main__":
    main()