import os
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import box
from matplotlib.patches import Patch

# === 0️⃣ 參數與配色設定 ===
output_folder = "./output"
os.makedirs(output_folder, exist_ok=True)

# 群集配色方案 (C1-C5)
CLUSTER_COLORS = {
    '高屏': '#D62728',           # C1 - 紅色
    '雲嘉南': '#BCBD22',         # C2 - 橄欖黃
    '苗中彰投': '#FF7F0E',       # C3 - 橘色
    '北北基桃竹': '#2CA02C',     # C4 - 綠色
    '宜花東': '#1F77B4'          # C5 - 藍色
}

# 分群 ID 與區域名稱對照
ID_TO_REGION = {
    1: '高屏',
    2: '雲嘉南',
    3: '苗中彰投',
    4: '北北基桃竹',
    5: '宜花東'
}

# 分群 ID 與區域名稱對照 - 圖例
ID_TO_REGION_LEGEND = {
    1: 'KaoPing',
    2: 'YunChiaNan',
    3: 'MiaoChungChangTou',
    4: 'GT & TaoChu',
    5: 'YiHuaTung'
}

# === 1️⃣ 載入資料 ===
cluster_csv_path = "../PM25_cluster_2019.csv"
cname_csv_path = "../ID_CNAME.csv"  # 新增的對應檔
gml_path = "../TOWN_MOI_1131028.gml"

# 讀取分群結果 (ID, cluster)
df_cluster_result = pd.read_csv(cluster_csv_path, dtype={"ID": str})

# 讀取 ID 與名稱對應表 (ID1_CITY, C_NAME)
df_cname = pd.read_csv(cname_csv_path, dtype={"ID1_CITY": str})

# 合併分群結果與名稱表
# 使用左邊的 ID 對應右邊的 ID1_CITY
df_final_cluster = df_cluster_result.merge(
    df_cname, 
    left_on="ID", 
    right_on="ID1_CITY", 
    how="inner"
)

# === 2️⃣ 讀取並轉換鄉鎮邊界 ===
print("正在讀取地理圖資 (GML)...")
taiwan_map = gpd.read_file(gml_path)
taiwan_map = taiwan_map.set_crs("EPSG:3824").to_crs("EPSG:4326")
taiwan_map = taiwan_map.rename(columns={"名稱": "town"})

# 移除離島以優化主島顯示
main_island_bounds = box(119.9, 21.8, 122.1, 25.5)
taiwan_main = taiwan_map[taiwan_map.intersects(main_island_bounds)].copy()

# === 3️⃣ 合併地理資訊與分群結果 ===
# 將 C_NAME 對應到地圖上的 town
map_with_cluster = taiwan_main.merge(
    df_final_cluster, 
    left_on="town", 
    right_on="C_NAME", 
    how="inner"
)

# === 4️⃣ 繪製地圖 ===
print("正在繪製分群地圖...")
fig, ax = plt.subplots(figsize=(8, 10))

# 繪製底色 (淺灰色背景)
taiwan_main.plot(ax=ax, color="#F5F5F5", edgecolor="#CCCCCC", linewidth=0.5)

# 根據 Cluster ID 進行填色
for cluster_id in range(1, 6):
    region_name = ID_TO_REGION[cluster_id]
    color = CLUSTER_COLORS[region_name]
    
    # 篩選該群資料
    subset = map_with_cluster[map_with_cluster["cluster"] == cluster_id]
    
    if not subset.empty:
        subset.plot(
            ax=ax, 
            color=color, 
            edgecolor="black", 
            linewidth=0.1, 
            label=region_name
        )

# 設定座標顯示範圍與關閉軸線
ax.set_xlim(119.9, 122.1)
ax.set_ylim(21.8, 25.5)
ax.set_axis_off()

# === 5️⃣ 標題與圖例 ===
plt.title("Geographic distribution of PM2.5 exposure clusters in Taiwan(2019)", fontsize=16, pad=10)

# 建立圖例 (C1-C5)
legend_elements = [
    Patch(facecolor=CLUSTER_COLORS[ID_TO_REGION[i]], edgecolor='black', 
          label=f"C{i}: {ID_TO_REGION_LEGEND[i]}")
    for i in range(1, 6)
]
ax.legend(handles=legend_elements, title="Clusters", loc="lower right", fontsize=10, frameon=True)

# === 6️⃣ 儲存與顯示 ===
plt.tight_layout()
output_filename = f"{output_folder}/Figure1.png"
plt.savefig(output_filename, dpi=300, bbox_inches="tight")
plt.close()

print(f"\n🎯 地圖繪製完成！")
print(f"✅ 圖片已儲存至：{output_filename}")