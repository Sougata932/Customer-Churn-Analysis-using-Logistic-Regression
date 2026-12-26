# Customer Churn Analysis using Logistic Regression

## 1. Problem statement

Telecom companies lose revenue when customers leave (churn), and keeping a customer usually costs much less than acquiring a new one. The aim of this project is to identify customers who are likely to churn, so that the company can act before they leave. This is a binary classification problem: `Churn = 1` (leaves) or `0` (stays).

## 2. Dataset

Three files are joined on `customerID`, giving 7,043 customers and 21 columns.

| File | Contents |
|---|---|
| `churn_data.csv` | Tenure, contract, billing, payment method, charges and churn status |
| `customer_data.csv` | Gender, senior citizen, partner and dependents |
| `internet_data.csv` | Internet service, multiple lines and add-on services |

`TotalCharges` had 11 blank values. After removing those rows, 7,032 customers remained, with a churn rate of 26.58%.

## 3. What I have done

1. **Loaded and merged** the three datasets.
2. **Explored the data** using summaries, count plots and box plots of tenure and monthly charges against churn.
3. **Cleaned the data:** converted `TotalCharges` to a number and mapped Yes/No columns to 1/0.
4. **Split the data** into 70% training (4,922 rows) and 30% test (2,110 rows).
5. **Encoded and scaled:** one-hot encoded the categorical columns, removed redundant "No service" columns and standardized the numeric columns.
6. **Selected features** using Recursive Feature Elimination (RFE), which kept 15.
7. **Built logistic regression models** and checked p-values and the Variance Inflation Factor (VIF).
8. **Chose a probability cutoff** using the ROC curve, the precision-recall curve and sensitivity/specificity.
9. **Tested the final model** on the test data.
10. **Examined the effect of each feature** on churn.

## 4. What I have added extra

### Four new features

| Feature | Meaning | Purpose |
|---|---|---|
| `TotalServices` | Number of services the customer uses | Measures how tied the customer is to the company |
| `AvgMonthlyCharge` | `TotalCharges / tenure` | The customer's long-run monthly spend |
| `ChargeDifference` | `MonthlyCharges - AvgMonthlyCharge` | Shows whether the current bill is above or below the usual one |
| `TenureGroup` | 0–12, 13–24, 25–48 and 49–72 months | Captures changes across the customer lifecycle |

Of these, only the **49–72 months tenure group** was selected by RFE for the model. The other three were explored but are not part of the final model.

### Other refinements

- Plots comparing the new features with churn.
- Shape checks after loading, merging and encoding.
- A reusable VIF function.
- A higher iteration limit for logistic regression inside RFE.
- The impact chart now includes all the model's features.

## 5. Results

### Choosing the cutoff (training data)

| Cutoff | Accuracy | Sensitivity | Specificity |
|---|---|---|---|
| 0.30 | 76.7% | 76.5% | 76.7% |
| 0.42 | 80% | 63% | 87% |
| 0.50 | 80.7% | 52.5% | 90.6% |

The cutoff of **0.30** was chosen because missing a customer who is about to leave is usually more costly than contacting one who would have stayed.

### Final performance

| Measure | Training | Test |
|---|---|---|
| Accuracy | 76.7% | 74.8% |
| Sensitivity (churners caught) | 76.5% | 73.7% |
| Specificity (loyal customers correctly identified) | 76.7% | 75.3% |
| Precision | 53.8% | 53.2% |

The ROC-AUC on the training data is **0.850**.

Test confusion matrix:

| | Predicted stay | Predicted churn |
|---|---|---|
| **Actually stayed** | 1,150 | 378 |
| **Actually churned** | 153 | 429 |

### Effect of each feature

An odds ratio above 1 means higher odds of churn, and below 1 means lower odds, with the other features held constant. All features below have p-values under 0.05.

| Feature | Odds ratio |
|---|---|
| Fiber optic internet | 2.63 |
| Tenure group 49–72 months | 2.22 |
| Senior citizen | 1.59 |
| Streaming TV | 1.51 |
| Paperless billing | 1.41 |
| Phone service | 0.73 |
| Tech support | 0.72 |
| Online security | 0.70 |
| Credit card (automatic) payment | 0.69 |
| Mailed check payment | 0.69 |
| One-year contract | 0.49 |
| No internet service | 0.36 |
| Tenure (per standard deviation) | 0.33 |
| Two-year contract | 0.26 |

The 49–72 months result must be read together with tenure. It does not mean long-standing customers churn more than new ones. It means they churn more than the straight-line tenure effect alone would predict.

The notebook's "Impact %" chart divides each coefficient by the sum of positive and negative coefficients. It shows direction and rough scale only, and the percentages should not be quoted as real effects.

## 6. Conclusion

The model **identifies about 74% of the customers who actually churned** in the test data. Training and test results are close, so there is no sign of serious overfitting. About 53% of the customers it flags really do churn, so it suits low-cost retention actions better than expensive offers.

Churn is associated with fiber optic internet, being a senior citizen, streaming TV and paperless billing. Longer contracts, longer tenure, tech support and online security are associated with less churn. These are associations and do not prove cause.

### Suggested business actions

- Offer incentives to move month-to-month customers to one-year or two-year contracts.
- Investigate price and service quality for fiber optic customers.
- Trial bundled tech support and online security for at-risk customers, and measure whether churn falls.
- Give extra onboarding and support to new and senior customers.

## 7. Limitations and future scope

- Two features in the final model still have VIF above 5: `PhoneService` (8.51) and the 49–72 months group (5.06). Their individual coefficients should be read with caution.
- The cutoff was chosen on the training data and the results come from one train-test split. Cross-validation would be more reliable.
- Test ROC-AUC could be added.
- Tree-based models such as Random Forest or XGBoost could be compared.

## 8. How to run

1. Open [Google Colab](https://colab.research.google.com) and upload `Customer_Churn_Analysis_Logistic_Regression.ipynb`.
2. Upload `churn_data.csv`, `customer_data.csv` and `internet_data.csv` to the Colab files panel.
3. Choose **Runtime → Run all**.
