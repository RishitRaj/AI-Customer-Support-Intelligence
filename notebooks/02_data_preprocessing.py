
import pandas as pd

# Load original dataset
df = pd.read_csv("data/tickets.csv")

# 1. Select relevant columns
df = df[[
    "Ticket Subject",
    "Ticket Description",
    "Ticket Type"
]]

# 2. Check missing values
print("Missing values before cleaning:")
print(df.isnull().sum())

# 3. Remove rows with missing values
df = df.dropna()

# 4. Remove duplicate records
df = df.drop_duplicates()

# 5. Combine subject and description
df["Ticket Text"] = (
    df["Ticket Subject"].astype(str) + " " +
    df["Ticket Description"].astype(str)
)

# 6. Remove unnecessary columns
df = df[["Ticket Text", "Ticket Type"]]

# 7. Remove empty text records
df = df[df["Ticket Text"].str.strip() != ""]

# 8. Reset index
df = df.reset_index(drop=True)

# 9. Display cleaned dataset
print("\nCleaned Dataset:")
print(df.head())

print("\nFinal Dataset Shape:", df.shape)

print("\nCategory Distribution:")
print(df["Ticket Type"].value_counts())

# 10. Save cleaned dataset
df.to_csv("data/cleaned_tickets.csv", index=False)

print("\nCleaned dataset saved successfully!")
