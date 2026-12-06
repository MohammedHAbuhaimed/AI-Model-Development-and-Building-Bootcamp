# Supervised Learning - Regression Project
## Predicting Next-Month Customer Spending

Part of the Supervised Learning assignment in the Tuwaiq Academy AI Model Development and Building Bootcamp.

## Problem Statement

Predict how much each customer will spend in October 2026 (`october_spend`, net SAR) using their profile and their orders from June to September 2026. The target is a number, so this is a regression problem.

## Dataset

| File | Rows | Description |
|---|---|---|
| `customer_profiles_challenge.csv` | 420 | One row per customer: city, loyalty tier, age, household size, income, preferred channel, support tickets, app sessions, marketing opt-in |
| `customer_transactions_challenge.csv` | 4,887 | One row per order: date, channel, category, quantity, subtotal, discount, shipping, refund, status, payment method, promo code |

The two files are joined on `customer_id`.

## EDA

- Ages and household sizes have impossible values (age -3 and 145, household size 0 and 18).
- Missing values in income, customer_since, preferred_channel, order_date, product_category and payment_method.
- 26 duplicate transaction ids, dates in 3 formats, and city / order status written in different ways.
- October spend is right skewed (median 238 SAR, max 5,074 SAR).
- Past spending has the strongest correlation with October spend (`total_spend` 0.62, `spend_sep` 0.58). Higher loyalty tiers spend more.

## Data Preprocessing

- Parsed the 3 date formats, removed duplicates, orders without a date and impossible subtotals
- Fixed text values (city, tier, status, category)
- Impossible ages / household sizes set to missing, then filled with the median inside the pipeline
- Net order spend = subtotal - discount + shipping - refund (min 0), cancelled orders = 0
- StandardScaler for numeric columns and one-hot encoding for city, loyalty tier and channel
- 80 / 20 train-test split (`random_state=42`)

## Feature Engineering

Built one row per customer from June-September orders only (October is only used for the target, so no leakage):
RFM (`recency_days`, `num_orders`, `total_spend`), `avg_order_value`, `max_order_value`, `avg_quantity`, `promo_rate`, `discount_rate`, `return_rate`, `cancel_rate`, `num_categories`, `app_order_share`, `spend_sep`, `spend_aug`, `active_months`, `high_spend_months`, and `tenure_days` from the profile.

## Models

All models are tuned with GridSearchCV (5-fold CV, MAE) on the training set.

| Model | Tuned hyperparameters |
|---|---|
| Linear Regression | - |
| KNN Regressor | n_neighbors, weights |
| Decision Tree Regressor | max_depth, min_samples_leaf |
| Random Forest Regressor | n_estimators, max_depth, min_samples_leaf |
| Gradient Boosting Regressor | n_estimators, learning_rate, max_depth |
| SVR | kernel, C, epsilon |

## Results (test set, 84 customers)

| Model | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| **SVR** | **246.2** | **174.8** | **247.0** | **0.457** |
| Linear Regression | 277.6 | 197.9 | 268.9 | 0.356 |
| Gradient Boosting | 259.8 | 207.0 | 271.9 | 0.341 |
| Random Forest | 251.5 | 208.2 | 283.8 | 0.282 |
| KNN | 257.8 | 210.4 | 280.9 | 0.297 |
| Decision Tree | 257.8 | 231.9 | 329.9 | 0.030 |

## Best Model

**SVR (linear kernel, C=10, epsilon=50)** had the lowest error in both cross validation and the test set. The relationship between past and next-month spending is mostly linear, and SVR's epsilon margin makes it less affected by the few very large spenders than normal Linear Regression. The tree models did not have enough data (336 training customers) to beat it.

## Conclusion

Past spending behaviour is the main driver of next-month spending, and profile columns like age and household size add very little. SVR is the best model with a test MAE of about 175 SAR and R² of 0.457. The R² is still under 0.5, so more months of history would probably help.

## How to Run

```
pip install pandas numpy matplotlib seaborn scikit-learn
```
Open `Mohammed_Abuhaimed_Supervised_Regression.ipynb` and run all cells (the two CSV files must be in the same folder).

## Files

- `Mohammed_Abuhaimed_Supervised_Regression.ipynb` - the notebook
- `customer_profiles_challenge.csv`, `customer_transactions_challenge.csv` - the data
