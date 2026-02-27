import pandas as pd
from pathlib import Path

# === 路徑設定 ===
exposure_path = Path("0-2_exposure_by_town/PM25_weekly_exposure_with_ID.csv")
cluster_dir = Path("0-3_clustering_result")

# === 區域名稱對應 ===
rank_region_map = {
    1: "高屏",
    2: "雲嘉南",
    3: "苗中彰投",
    4: "北北基桃竹",
    5: "宜花東"
}

# === 讀取 PM2.5 暴露資料 ===
exposure_df = pd.read_csv(exposure_path, dtype={"ID": str})

# === 儲存結果 ===
results = []

# === 逐一處理 rank1 ~ rank5 ===
for rank, region_name in rank_region_map.items():
    cluster_path = cluster_dir / f"PM25_time_group_2019_rank{rank}.csv"
    
    cluster_df = pd.read_csv(cluster_path, dtype={"ID": str})
    
    # 依 ID 合併 PM2.5 資料
    merged_df = exposure_df.merge(
        cluster_df[["ID"]],
        on="ID",
        how="inner"
    )
    
    # 計算統計量
    mean_pm25 = merged_df["PM25"].mean()
    std_pm25 = merged_df["PM25"].std()
    
    results.append({
        "region": region_name,
        "rank": rank,
        "mean": mean_pm25,
        "std": std_pm25,
        "data_count": len(merged_df)
    })

# === 結果整理成 DataFrame ===
result_df = pd.DataFrame(results)
result_df = result_df.round(2)

# === 顯示結果 ===
print(result_df)

result_df.to_csv('./pm25_mean_std.csv', index=False, encoding="utf-8-sig")
