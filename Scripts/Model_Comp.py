import pandas as pd
pd.set_option('display.max_columns', None)
from Imports import PyFunc as ps

files = [
    "Model_Results_Week_3.md",
    "Model_Results_Week_4.md",
    "Model_Results_Week_5.md",
    "Model_Results_Week_6.md",
    "Model_Results_Week_7.md",
    "Model_Results_Week_8.md",
    "Model_Results_Week_9.md",
    "Model_Results_Week_10.md",
    "Model_Results_Week_11.md",
    "Model_Results_Week_12.md",
    "Model_Results_Week_13.md",
    "Model_Results_Week_14.md",
    "Model_Results_Week_15.md",
    "Model_Results_Week_16.md"
]


def read_markdown_tables(file):
    with open(file, "r") as f:
        lines = f.readlines()

    tables = []
    current_table = []

    for line in lines:
        line = line.strip()

        if line.startswith("|") and line.endswith("|"):
            current_table.append(line)
        elif current_table:
            tables.append(current_table)
            current_table = []

    if current_table:
        tables.append(current_table)

    dfs = []

    for table in tables:
        # Remove markdown separator row
        table = [
            row for row in table
            if not all(c.strip().replace("-", "").replace(":", "") == "" for c in row.strip("|").split("|"))]

        rows = [[value.strip() for value in row.strip("|").split("|")]for row in table]

        dfs.append(pd.DataFrame(rows[1:],columns=rows[0],))

    return dfs


# Load files
dfs = []

for file in files:
    tables = read_markdown_tables(file)

    for df in tables:
        df["Run"] = file
        dfs.append(df)


# Combine
all_stats = pd.concat(dfs, ignore_index=True)


metrics = [
    "MAE",
    "Bias",
    "RMSE",
    "Exact",
    "Within1",
    "Precision",
    "Recall",
    "F1",
]

for metric in metrics:
    all_stats[metric] = pd.to_numeric(all_stats[metric],errors="coerce",)


for metric in metrics:
    table = all_stats.pivot_table(index=["Pos", "Stat"],columns="Run",values=metric,sort=False,)

output = []

for metric in metrics:
    table = all_stats.pivot_table(index=["Pos", "Stat"],columns="Run",values=metric,sort=False,)

    output.append(f"# {metric}\n")
    output.append(table.to_markdown())
    output.append("\n")

with open("Model_Comparison.md", "w") as f:
    f.write("\n".join(output))

WEEK = 16

df1 = pd.read_csv(f"CSVs/Week_{WEEK}_Game_Predictions.csv")
df2 = pd.read_csv(f"CSVs/Week_{WEEK}_Scores_2026.csv", sep=",", quoting=3)
results, summary = ps.validate_nfl_predictions(df1, df2)

with open(f"Week_{WEEK}_Validation_Results.md", "w") as f:
    f.write(f"# Week {WEEK} NFL Prediction Results\n\n")
    f.write("## Overall Summary\n\n")
    f.write(summary.to_markdown(index=False))
    f.write("\n\n## Game-by-Game Results\n\n")
    f.write(results.to_markdown(index=False))





from pathlib import Path
import re

files = sorted(Path(".").glob("Week_*_Validation_Results.md"))
weekly, totals = [], {}

counts = ["Games", "Correct Winners", "Incorrect Winners", "ATS Wins", "ATS Losses", "ATS Pushes"]

averages = [
    "Winner Accuracy %", "Average Home Score Error", "Average Away Score Error",
    "Average Score Error", "Average Total Error", "Average Score Bias",
    "Average Total Points Bias", "Average Spread Error", "Spread Bias",
    "Within 3 Points %", "Within 7 Points %", "Within 10 Points %"
]

for file in files:
    text = file.read_text()
    section = re.search(r"## Overall Summary\s*\n(.*?)(?=\n## |\Z)", text, re.S)
    if not section: continue
    lines = [l for l in section.group(1).splitlines() if l.strip().startswith("|")]
    headers = [x.strip() for x in lines[0].strip("|").split("|")]
    values = [x.strip() for x in lines[2].strip("|").split("|")]
    row = dict(zip(headers, values))
    row["Week"] = re.search(r"Week_(\d+)", file.name).group(1)
    for col in headers: row[col] = float(row[col].replace(",", ""))
    weekly.append(row)
    for col in counts: totals[col] = totals.get(col, 0) + row[col]

games = totals["Games"]

for col in averages:
    totals[col] = sum(r[col] * r["Games"] for r in weekly) / games if games else 0

decisions = totals["ATS Wins"] + totals["ATS Losses"]
totals["ATS Win %"] = totals["ATS Wins"] / decisions * 100 if decisions else 0

output = ["# NFL Season Validation Results", "", "## Weekly Summaries", ""]

columns = ["Week"] + headers
rows = [[row["Week"]] + [f"{row[h]:.2f}" for h in headers] for row in weekly]
widths = [max(len(columns[i]), *(len(str(r[i])) for r in rows)) for i in range(len(columns))]

output.append("| " + " | ".join(columns[i].ljust(widths[i]) for i in range(len(columns))) + " |")
output.append("|-" + "-|-".join("-" * w for w in widths) + "-|")

for row in rows:
    output.append("| " + " | ".join(str(row[i]).rjust(widths[i]) for i in range(len(columns))) + " |")

output += ["", "## Season Totals", "", "| Metric | Total |", "|---|---:|"]

for col in counts + averages + ["ATS Win %"]:
    output.append(f"| {col} | {totals[col]:,.2f} |")

Path("Season_Validation_Results.md").write_text("\n".join(output), encoding="utf-8")
print("Created Season_Validation_Results.md")