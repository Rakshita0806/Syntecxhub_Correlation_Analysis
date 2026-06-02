import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os

# Create outputs folder if not exists
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("data/housing.csv")

# Select numeric columns
numeric_df = df.select_dtypes(include=np.number)

# Correlation Matrix
corr_matrix = numeric_df.corr(method="pearson")

# -----------------------------
# HEATMAP
# -----------------------------
plt.figure(figsize=(12, 8))

mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Pearson Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/heatmap.png")
plt.close()

# -----------------------------
# PAIRPLOT (SCATTER MATRIX)
# -----------------------------
selected_columns = numeric_df.columns[:5]

pair_plot = sns.pairplot(
    numeric_df[selected_columns],
    corner=True
)

pair_plot.fig.suptitle(
    "Pairwise Relationships (Scatter Matrix)",
    y=1.02
)

pair_plot.savefig("outputs/pairplot.png")
plt.close()

# -----------------------------
# STRONGEST RELATIONSHIPS
# -----------------------------
corr_pairs = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)

corr_pairs = corr_pairs.stack()

strongest_positive = corr_pairs.sort_values(
    ascending=False
).head(5)

strongest_negative = corr_pairs.sort_values(
    ascending=True
).head(5)

print("\nTop Positive Correlations:")
print(strongest_positive)

print("\nTop Negative Correlations:")
print(strongest_negative)

# -----------------------------
# SUMMARY REPORT
# -----------------------------
summary = f"""
CORRELATION ANALYSIS SUMMARY

Total Numeric Features Analysed: {len(numeric_df.columns)}

Top 5 Positive Correlations:
{strongest_positive}

Top 5 Negative Correlations:
{strongest_negative}

Interpretation:
The heatmap visualizes Pearson correlation coefficients among numerical features.
Positive values indicate variables that increase together, while negative values
indicate inverse relationships.

The pairplot (scatter matrix) helps identify trends, clusters, and linear
relationships between important variables.

The strongest positive correlations suggest features that move together and may
be useful predictors. Strong negative correlations indicate inverse behaviour
between variables.
"""

with open("outputs/summary.txt", "w") as file:
    file.write(summary)

print("\nAnalysis Completed Successfully!")
print("Files saved in outputs folder.")