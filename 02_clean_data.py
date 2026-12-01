import os
import pandas as pd

os.makedirs("processed", exist_ok=True)
df = pd.read_csv("DataCoSupplyChainDataset.csv", encoding="latin1")
df.columns = [c.strip().lower().replace(" ", "_").replace("(", "").replace(")", "") for c in df.columns]
df["is_late"] = (df["delivery_status"] == "Late delivery").astype(int)
pre_dispatch_cols = [c for c in ["order_region", "market", "category_name", "shipping_mode", "order_item_quantity", "order_item_product_price", "order_item_discount_rate", "days_for_shipment_scheduled", "is_late"] if c in df.columns]
cleaned = df[pre_dispatch_cols].dropna()
cleaned.to_csv("processed/dataco_cleaned.csv", index=False)
print("Saved rows:", len(cleaned), "| Late rate:", round(cleaned["is_late"].mean() * 100, 2), "%%")
