# Supervised Learning - Classification Project
## Predicting High Spenders Next Month

Part of the Supervised Learning assignment in the Tuwaiq Academy AI Model Development and Building Bootcamp.

## Problem Statement

Predict if a customer will be a **high spender** in October 2026 (net spend of 250 SAR or more) using their profile and their orders from June to September 2026. The target `high_spender` is 1 or 0, so this is a binary classification problem. This helps the marketing team decide who to target with offers.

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
- The classes are almost balanced: 217 not high spender, 203 high spender.
- Only 34% of Bronze customers are high spenders vs 81% of Platinum. High spenders spent about double in June-September.

## Data Preprocessing

- Parsed the 3 date formats, removed duplicates, orders without a date and impossible subtotals
- Fixed text values (city, tier, status, category)
- Impossible ages / household sizes set to missing, then filled with the median inside the pipeline
- Net order spend = subtotal - discount + shipping - refund (min 0), cancelled orders = 0
- StandardScaler for numeric columns and one-hot encoding for city, loyalty tier and channel
- 80 / 20 stratified train-test split (`random_state=42`)

## Feature Engineering

Built one row per customer from June-September orders only (October is only used for the target, so no leakage):
RFM (`recency_days`, `num_orders`, `total_spend`), `avg_order_value`, `max_order_value`, `avg_quantity`, `promo_rate`, `discount_rate`, `return_rate`, `cancel_rate`, `num_categories`, `app_order_share`, `spend_sep`, `spend_aug`, `active_months`, `high_spend_months`, and `tenure_days` from the profile.

## Models

All models are tuned with GridSearchCV (5-fold CV, F1) on the training set.

| Model | Tuned hyperparameters |
|---|---|
| Logistic Regression | C |
| KNN Classifier | n_neighbors, weights |
| Decision Tree Classifier | max_depth, min_samples_leaf |
| Random Forest Classifier | n_estimators, max_depth, min_samples_leaf |
| Gradient Boosting Classifier | n_estimators, learning_rate, max_depth |
| SVC | kernel, C |
| Naive Bayes (Gaussian) | var_smoothing |

## Results (test set, 84 customers)

| Model | CV F1 | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **Random Forest** | **0.692** | **0.702** | 0.700 | 0.683 | **0.691** | 0.768 |
| SVC | 0.649 | 0.690 | 0.674 | **0.707** | 0.690 | 0.747 |
| KNN | 0.621 | 0.690 | 0.683 | 0.683 | 0.683 | 0.734 |
| Logistic Regression | 0.655 | 0.667 | 0.676 | 0.610 | 0.641 | **0.779** |
| Naive Bayes | 0.608 | 0.690 | **0.800** | 0.488 | 0.606 | 0.776 |
| Gradient Boosting | 0.667 | 0.607 | 0.595 | 0.610 | 0.602 | 0.682 |
| Decision Tree | 0.626 | 0.619 | 0.615 | 0.585 | 0.600 | 0.695 |

Confusion matrices and ROC curves for all models are in the notebook.

## Best Model

**Random Forest (300 trees, max_depth=4, min_samples_leaf=10)** was the best in cross validation and on the test set (accuracy 0.702, F1 0.691). Combining many small trees fixes the instability of a single Decision Tree, it can learn non-linear patterns that Logistic Regression can't, and the small depth keeps it from overfitting the 336 training customers.

## Conclusion

Past spending features (`total_spend`, `max_order_value`, `avg_order_value`, `spend_sep`) are the strongest predictors of being a high spender. Random Forest is the best model with about 70% accuracy and F1. The threshold can be changed depending on whether the business wants to catch more high spenders (recall) or make fewer mistakes (precision).

## How to Run

```
pip install pandas numpy matplotlib seaborn scikit-learn
```
Open `Mohammed_Abuhaimed_Supervised_Classification.ipynb` and run all cells (the two CSV files must be in the same folder).

## Files

- `Mohammed_Abuhaimed_Supervised_Classification.ipynb` - the notebook
- `customer_profiles_challenge.csv`, `customer_transactions_challenge.csv` - the data
