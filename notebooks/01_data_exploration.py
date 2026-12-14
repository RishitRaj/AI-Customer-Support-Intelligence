
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("data/tickets.csv")

# Display first 5 rows
print(df.head())

# Dataset dimensions
print("Shape:", df.shape)

# Column names
print("\nColumns:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
df.info()

# Statistical summary
print("\nStatistical Summary:")
print(df.describe(include="all"))

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Rows:", df.duplicated().sum())


# Distribution of ticket categories
print(df["Ticket Type"].value_counts())

plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    x="Ticket Type",
    order=df["Ticket Type"].value_counts().index
)

plt.title("Distribution of Customer Support Tickets")
plt.xlabel("Ticket Category")
plt.ylabel("Number of Tickets")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()
