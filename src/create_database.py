
import pandas as pd
import sqlite3
import os
import shutil

# 1. Load the three datasets
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")

# plans needs no cleaning: copy it unchanged into data/clean
shutil.copyfile("data/raw/plans.csv", "data/clean/plans.csv")

# 2. Create database folder if required
os.makedirs("data", exist_ok=True)

# 3. Connect to SQLite database
connection = sqlite3.connect("data/tataplay.db")

# 4. Store datasets as database tables
subscribers.to_sql(
    "subscribers",
    connection,
    if_exists="replace",
    index=False
)

recharges.to_sql(
    "recharges",
    connection,
    if_exists="replace",
    index=False
)

plans.to_sql(
    "plans",
    connection,
    if_exists="replace",
    index=False
)

# 5. Verify tables
cursor = connection.cursor()

cursor.execute("""
SELECT name
FROM sqlite_master
WHERE type = 'table';
""")

print("Tables created:")
for table in cursor.fetchall():
    print(table[0])

# 6. Verify row counts
for table in ["subscribers", "recharges", "plans"]:
    count = pd.read_sql_query(
        f"SELECT COUNT(*) AS total FROM {table}",
        connection
    )
    print(f"{table}: {count.iloc[0, 0]} rows")

connection.close()

print("\nSQLite database created successfully!")
