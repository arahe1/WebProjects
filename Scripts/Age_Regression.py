import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import subprocess
pd.set_option('display.max_columns', None)
from Imports import PyFunc as ps

listicle = ps.get_nfl_week_files(2025, folder="CSVs") + ps.get_nfl_week_files(2026, folder="CSVs")
#listicle = listicle + ps.get_nfl_week_files(2026, folder="CSVs")
DFs = ps.importstats(listicle) 
Schedule = ps.schedulemaker('CSVs/Schedule_2026.csv')
Week = 1
Total_Stats = ps.totalstatcombiner(DFs)
IndividualTotals = ps.individualtotals(DFs)

Age_Curve, curves = ps.build_age_curves(Total_Stats)


for pos in curves:
    for metric in curves[pos]:

        coef = curves[pos][metric]['coef']
        knots = curves[pos][metric]['knots']
        if pos == 'QB':
            ages = np.linspace(20, 45, 200)
        elif pos == 'RB':
            ages = np.linspace(20, 35, 200)
        elif pos == 'WR':
            ages = np.linspace(20, 40, 200)
        elif pos == 'TE':
            ages = np.linspace(20, 40, 200)
        

        basis = np.column_stack([ages, *[(np.maximum(ages-k, 0)**3 - np.maximum(ages-knots[-1], 0)**3 * (knots[-2]-k)/(knots[-1]-knots[-2]) + np.maximum(ages-knots[-2], 0)**3 * (knots[-1]-k)/(knots[-1]-knots[-2])) for k in knots[:-2]]])
        values = basis @ coef

        plt.figure(figsize=(8, 5))
        plt.plot(ages, values)
        plt.xlabel("Age")
        plt.ylabel(metric)
        plt.title(f"{pos} {metric} Aging Curve")
        plt.grid(True)
        plt.show()


