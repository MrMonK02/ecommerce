import pandas as pd

orders = pd.read_csv("data/olist_orders_dataset.csv")
customers = pd.read_csv("data/olist_customers_dataset.csv")
items = pd.read_csv("data/olist_order_items_dataset.csv")

orders['order_purchase_timestamp'] = pd.to_datetime(
    orders['order_purchase_timestamp']
)

df = orders.merge(customers, on='customer_id') \
           .merge(items, on='order_id')

df = df.dropna()

df.to_csv("data/cleaned_data.csv", index=False)

print("ETL Done")
