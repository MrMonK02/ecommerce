import pandas as pd

df = pd.read_csv("data/cleaned_data.csv")

df['total_price'] = df['price'] + df['freight_value']

customer_df = df.groupby('customer_unique_id').agg({
    'order_id': 'count',
    'total_price': 'sum'
}).rename(columns={
    'order_id': 'total_orders',
    'total_price': 'total_spent'
}).reset_index()

customer_df.to_csv("data/features.csv", index=False)

print("Features Created")