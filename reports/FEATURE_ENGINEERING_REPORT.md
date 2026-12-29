# Feature Engineering Report

## Overview

The following features were added to the cleaned supply‑chain dataset. All original columns are retained unchanged.

## Created Features

- **year**

- **month**

- **day**

- **dayofweek**

- **weekofyear**

- **quarter**

- **is_month_start**

- **is_month_end**

- **inventory_gap**

- **inventory_to_demand_ratio**

- **stockout_risk**

- **days_of_stock**

- **price_change_7d**

- **promotion_lag_1**

- **promo_rate_last_30d**

- **lag_1_units_sold**

- **lag_7_units_sold**

- **lag_30_units_sold**

- **rolling_7_units_sold_mean**

- **rolling_30_units_sold_mean**

- **rolling_7_units_sold_std**

- **rolling_7_order_qty_mean**

- **rolling_30_order_qty_sum**

- **rolling_14_supplier_lead_time_mean**


## Assumptions

* The dataset does not contain `SKU_ID` or `Warehouse_ID`. * All lag and rolling features are grouped **solely by `Supplier_ID`**. * Chronological order is enforced within each `Supplier_ID` before any calculations.

## Leakage Prevention

All lag and rolling statistics are computed **after shifting** the series, ensuring that only historical observations are used for each row. Groupings are performed by `Supplier_ID` and rows are sorted chronologically before any calculation.
