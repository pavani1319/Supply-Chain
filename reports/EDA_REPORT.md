# Exploratory Data Analysis Report

**Rows:** 91,250

**Columns:** 15

## Data Types

- Date: datetime64[us]

- SKU_ID: str

- Warehouse_ID: str

- Supplier_ID: str

- Region: str

- Units_Sold: int64

- Inventory_Level: int64

- Supplier_Lead_Time_Days: int64

- Reorder_Point: int64

- Order_Quantity: int64

- Unit_Cost: float64

- Unit_Price: float64

- Promotion_Flag: int64

- Stockout_Flag: int64

- Demand_Forecast: float64


## Missing Values


## Duplicate Rows

0 duplicates found (removed during cleaning).


## Generated Charts

![daily_demand](images/daily_demand.png)

![inventory_distribution](images/inventory_distribution.png)

![stockout_distribution](images/stockout_distribution.png)

![demand_by_region](images/demand_by_region.png)

![demand_by_sku](images/demand_by_sku.png)

![inventory_vs_reorder_point](images/inventory_vs_reorder_point.png)

![lead_time_distribution](images/lead_time_distribution.png)

![order_quantity_distribution](images/order_quantity_distribution.png)

![price_vs_demand](images/price_vs_demand.png)

![promotion_vs_demand](images/promotion_vs_demand.png)


*Report generated automatically by `src/data/eda.py`.*
