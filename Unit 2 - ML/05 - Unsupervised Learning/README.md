# Unsupervised Learning Project
## Discovering Customer Segments and Unusual Customers

Part of the Unsupervised Learning assignment in the Tuwaiq Academy AI Model Development and Building Bootcamp.

## Goal

Use the same customer data from my Classification and Regression projects, but without any target, to find hidden customer groups and unusual customers.

## Dataset

| File | Rows | Description |
|---|---|---|
| `customer_profiles_challenge.csv` | 420 | One row per customer (city, loyalty tier, age, income, ...) |
| `customer_transactions_challenge.csv` | 4,887 | One row per order (date, channel, category, subtotal, discount, refund, status, ...) |

Same cleaning and feature engineering as the supervised projects (one row per customer from June-September orders).

## 1. Data Preparation

- Removed the previous targets `october_spend` and `high_spender` (kept aside only to interpret the clusters at the end)
- Selected 5 shopping-behaviour features: `recency_days`, `num_orders`, `total_spend`, `avg_order_value`, `return_rate` (profile columns were near-zero correlation noise, other spend columns were repeated information)
- `log1p` on the skewed spend features, then StandardScaler

## 2. Clustering

| Algorithm | Hyperparameters tried | Chosen | Silhouette |
|---|---|---|---|
| K-Means | k = 2-10, init, n_init | k = 3 | 0.281 |
| Hierarchical | ward / complete / average / single, k = 2-5 | ward, k = 3 | 0.266 |
| DBSCAN | eps 0.6-1.5, min_samples 5 / 10 | eps = 1.2, min_samples = 5 | 0.504 (but 395 of 420 in one cluster + 20 noise) |

Evaluated with the Elbow Method, Silhouette Score, dendrogram and k-distance plot.

## 3. PCA

- 2 components = 75.8% of the variance, 3 components = 89.4%
- PC1 = customer value (spend / orders), PC2 = returns vs inactivity
- K-Means after PCA: silhouette 0.381 (2 PCs) with almost the same groups (ARI 0.837)

## 4. Anomaly Detection

Isolation Forest (5%) found 21 unusual customers: 3 very high value VIPs (up to 12,266 SAR) and 18 low-value customers with many returns or a long time without ordering. 12 of them were also found by LOF and 14 were DBSCAN noise.

## 5. Results

**Final model: K-Means (k = 3)** - balanced clusters, better scores than Ward, and the most stable after PCA.

| Segment | Customers | Description | High spender rate in October |
|---|---|---|---|
| Loyal High-Value | 182 | most orders, highest spend, bought recently | 67% |
| Occasional / Fading | 158 | long time since last order, few orders | 36% |
| Returners | 80 | return 28% of orders, cheapest orders | 30% |

New insights compared to supervised learning: the clusters found the high spenders without labels, two groups with the same low spending need different actions (fix returns vs re-activation), 33 Bronze customers behave like VIPs, and the anomalies explain the big errors of the regression model.

## How to Run

```
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```
Open `Mohammed_Abuhaimed_Unsupervised_Learning.ipynb` and run all cells (the two CSV files must be in the same folder).
