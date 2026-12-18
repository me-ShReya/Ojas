import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv("Machine_Predictive_Maintenance.csv")

# Inspect the dataset
print("\nFirst five rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types and missing values:")
df.info()

print("\nMissing values per column:")
print(df.isnull().sum())

print("\nStatistical summary:")
print(df.describe())

# Check the target distribution
print("\nMachine failure counts:")
print(df["Machine failure"].value_counts())

# Plot the target distribution
df["Machine failure"].value_counts().sort_index().plot(
    kind="bar",
    title="Machine Failure Distribution",
    xlabel="Machine failure (0 = No, 1 = Yes)",
    ylabel="Number of records"
)

plt.tight_layout()
plt.show()
