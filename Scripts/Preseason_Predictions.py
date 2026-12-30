import pandas as pd
import numpy as np
import os
import subprocess
pd.set_option('display.max_columns', None)
from Imports import PyFunc as ps


listicle = ps.get_nfl_week_files(2025, folder="CSVs") + ps.get_nfl_week_files(2026, folder="CSVs")
DFs = ps.importstats(listicle) 
Schedule = ps.schedulemaker('CSVs/Schedule_2026.csv')
Total_Stats = ps.totalstatcombiner(DFs)
IndividualTotals = ps.individualtotals(DFs)
Useful = ps.usefulstats(DFs, Total_Stats, IndividualTotals)
Useful['Team'] = Useful['Team'].replace('WAS', 'WSH')
Age_Curve, curves = ps.build_age_curves(Total_Stats)
depth_chart_df = ps.get_depth_charts()
draft_df = ps.get_nfl_draft(2026)
rookies = draft_df[["Player"]].drop_duplicates().assign(Rookie=1)
Useful = Useful.drop(columns=["Team", "Pos."])
depth_chart_df = depth_chart_df.merge(rookies, on=["Player"], how="left")
depth_chart_df["Rookie"] = depth_chart_df["Rookie"].fillna(0).astype(int)
efficiency = ps.get_efficiency(Useful)
depth_chart_df = depth_chart_df.merge(efficiency, on="Player", how="left")
depth_chart_df = ps.assign_rookie_rates(depth_chart_df)
print(depth_chart_df)



# df = ps.add_fantasy_points(df)
# dfs = ps.split_df_by_position(df) 

# full_path = os.path.join('CSVs', 'PreSeason_2026.csv')
# df.to_csv(full_path, index=False)

# ps.preseason_prediction_html(dfs)

# with open("Useful_Totals.md", "w", encoding="utf-8") as f:
#     useful_totals.to_markdown(buf=f, index=False)
    
# with open("2025_stats.md", "w", encoding="utf-8") as f:
#     Previous_Year.to_markdown(buf=f, index=False)

# with open("Team_Totals_Future.md", "w", encoding="utf-8") as f:
#     team_totals_future.to_markdown(buf=f, index=False)

# with open("Preseason_2026.md", "w", encoding="utf-8") as f:
#     df.to_markdown(buf=f, index=False)




print("Preseason Finished")


