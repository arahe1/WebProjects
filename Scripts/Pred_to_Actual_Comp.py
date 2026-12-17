import pandas as pd
import os
import subprocess
pd.set_option('display.max_columns', None)
from Imports import PyFunc as ps

listicle = ps.get_nfl_week_files(2026, folder="CSVs")
DFs = ps.importstats(listicle)

combined_df = pd.concat(DFs, ignore_index=True)

avg_offsnaps_df = (
    combined_df.groupby('Player', as_index=False)['OffSnp']
    .mean()
    .rename(columns={'OffSnp': 'Avg_OffSnp'})
    .sort_values(by='Avg_OffSnp', ascending=False)
    .reset_index(drop=True)
)

WEEK = 14

df1 = pd.read_csv("CSVs/SuperFlex.csv")
df2 = pd.read_csv(f"CSVs/Week_{WEEK}_NFL_2026.csv", sep=",", quoting=3)
df2 = df2.rename(columns={"Att.1": "RushAtt", "Yds": "PassYds","TD": "PassTD","Yds.2": "RushYds","TD.1": "RushTD","Yds.3": "RecYds","TD.2": "RecTD"})

# Remove Players with less than 50% of average snaps to avoid using injured players in the model comp
df3 = df2.merge(avg_offsnaps_df, on='Player', how='left')
df3 = df3[df3['OffSnp'] < (df3['Avg_OffSnp'] * 0.50)].copy()
df3 = df3[['Player']]
df2 = df2[~df2['Player'].isin(df3['Player'])].copy()
df1 = df1[~df1['Player'].isin(df3['Player'])].copy()


stats = ['PassYds', 'PassTD', 'Int', 'Rec', 'RecYds', 'RecTD', 'RushAtt', 'RushYds', 'RushTD']
merged = df1[["Player", "Pos."] + stats].merge(df2[["Player", "Pos."] + stats], on="Player", suffixes=("_df1", "_df2"))

position_stats = {
    "QB": ["PassYds", "PassTD", "Int", "RushAtt", "RushYds", "RushTD"],
    "RB": ["RushAtt", "RushYds", "RushTD", "Rec", "RecYds", "RecTD"],
    "WR": ["Rec", "RecYds", "RecTD", "RushAtt", "RushYds", "RushTD"],
    "TE": ["Rec", "RecYds", "RecTD", "RushAtt", "RushYds", "RushTD"]
}

cols = ["PassYds_pct_diff", "PassTD_pct_diff", "Int_pct_diff", "Rec_pct_diff", "RecYds_pct_diff", "RecTD_pct_diff", "RushAtt_pct_diff", "RushYds_pct_diff", "RushTD_pct_diff"]

positions = sorted(df1["Pos."].dropna().unique())
results = []

results = []

for pos, stats_for_pos in position_stats.items():
    pos_data = merged[merged["Pos._df1"] == pos]

    for stat in stats_for_pos:
        pred = pos_data[f"{stat}_df1"]
        actual = pos_data[f"{stat}_df2"]
        error = pred - actual
        active = actual != 0
        active_error = error[active]

        result = {
            "Pos": pos,
            "Stat": stat,
            "MAE": error.abs().mean(),
            "MAE_Active": active_error.abs().mean(),
            "Active_Count": active.sum(),
            "Total_Count": actual.notna().sum(),
            "Bias": error.mean(),
            "RMSE": (error ** 2).mean() ** 0.5,
            "RMSE_Active": (active_error ** 2).mean() ** 0.5,
            "Exact": (pred.round() == actual).mean() * 100,
            "Within1": (abs(pred.round() - actual) <= 1).mean() * 100

        }

        if stat in ["PassTD", "Int", "RecTD", "RushTD"]:
            predicted_event = pred.round() > 0
            actual_event = actual > 0

            tp = (predicted_event & actual_event).sum()
            fp = (predicted_event & ~actual_event).sum()
            fn = (~predicted_event & actual_event).sum()

            precision = tp / (tp + fp) if tp + fp else 0
            recall = tp / (tp + fn) if tp + fn else 0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

            result["Precision"] = precision * 100
            result["Recall"] = recall * 100
            result["F1"] = f1 * 100

        results.append(result)

position_results = pd.DataFrame(results)


#print(position_results.head(10))

with open(f"Model_Results_Week_{WEEK}.md", "w") as f:
    for pos in position_results["Pos"].unique():
        f.write(f"# {pos}\n\n")
        f.write(position_results[position_results["Pos"] == pos].to_markdown(index=False))
        f.write("\n\n")










