import pandas as pd

# read the fixed labels (normal comma CSV)
labels = pd.read_csv("labels.csv")

# keep only quantitative figures
q = labels[labels["Label"] == "Q"].copy()

# names that still need changing to match the paper
FIX = {
    "Distribuzioni": "Frequency",     # all 6 are density curves
    "Bar + Line": "Bar Grouped",      # two bar series + lines
}
q["Type"] = q["Type"].replace(FIX)

print(len(q), "Q figures")
print(q["Type"].value_counts())

q.to_csv("q_labels.csv", index=False)