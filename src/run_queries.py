
import sqlite3
import pandas as pd

connection = sqlite3.connect("data/tataplay.db")

with open("sql/queries.sql", "r") as file:
    sql_content = file.read()

queries = [q.strip() for q in sql_content.split(";") if q.strip()]

for i, query in enumerate(queries, start=1):

    print("\n" + "=" * 50)
    print(f"QUERY {i} RESULTS")
    print("=" * 50)

    result = pd.read_sql_query(query, connection)

    if i == 1:
        # Q1: Revenue by plan
        print(result.to_string(index=False))

    elif i == 2:
        # Q2: Subscribers who never recharged
        print("Subscribers who never recharged:", len(result))
        print("Tenure 0:", (result["tenure_months"] == 0).sum())
        print(result.head(10).to_string(index=False))

    elif i == 3:
        # Q3: Ranking in each city
        top_rank = result[result["revenue_rank"] == 1]

        print("Total subscribers ranked:", len(result))
        print("\nNumber of rank-1 subscribers in each city:")
        print(top_rank.groupby("city").size().to_string())

        print("\nTop 3 subscribers in each city:")
        print(
            result.groupby("city")
            .head(3)
            .to_string(index=False)
        )

    elif i == 4:
        # Q4: Running total
        print(result.to_string(index=False))

        if not result.empty:
            print("\nFinal running total:", result["running_total"].iloc[-1])

connection.close()
