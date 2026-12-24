import pandas as pd
import os
import subprocess
pd.set_option('display.max_columns', None)
from Imports import PyFunc as ps

listicle = ps.get_nfl_week_files(2026, folder="CSVs")
DFs = ps.importstats(listicle)
Schedule = ps.schedulemaker('CSVs/Schedule_2026.csv')
Week = len(DFs)+1
Total_Stats = ps.totalstatcombiner(DFs)
IndividualTotals = ps.individualtotals(DFs)
#print(IndividualTotals.loc[IndividualTotals["Player"] == "Kirk Cousins"].to_string(index=False))
Useful = ps.usefulstats(DFs, Total_Stats, IndividualTotals)
Useful['Team'] = Useful['Team'].replace('WAS', 'WSH')
schedule_df = ps.get_schedule(Schedule, Week)
print("WASHINGTON IN USEFUL BEFORE MERGE:")
print(Useful.loc[Useful['Team'] == 'WSH', ['Player', 'Team']].to_string(index=False))

print("\nWASHINGTON IN SCHEDULE:")
print(schedule_df.loc[schedule_df['Team'] == 'WSH'].to_string(index=False))
Useful = Useful.merge(schedule_df,on='Team',how='left')
print("\nWASHINGTON AFTER MERGE:")
print(Useful.loc[Useful['Team'] == 'WSH', ['Player', 'Team', 'Opp']].to_string(index=False))
TeamTotals = ps.teamtotals(DFs, Schedule)
TeamTotals = ps.apply_corrections(TeamTotals, DFs)
SuperFlex = ps.weeklySuperFlexdataframe(Useful, TeamTotals)
SuperFlex = ps.get_starting_qbs(SuperFlex)
SuperFlex = ps.injuryremovalweekly(SuperFlex)
All_DataFrames = ps.weeklyfinaldataframes(SuperFlex)
df = All_DataFrames['SuperFlex']

full_path = os.path.join('CSVs', 'Useful.csv')
Useful.to_csv(full_path, index=False)

full_path = os.path.join('CSVs', 'SuperFlex.csv')
df.to_csv(full_path, index=False)

ps.weeklyhtml(All_DataFrames, Week)

print("Predictions Updated")




