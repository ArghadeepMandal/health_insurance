# Health Insurance Lead Prediction

## Problem
FinMan, a financial services company, wants to cross-sell health insurance to existing customers. The task is to predict whether a customer will show interest in the recommended policy (`Response`: 1 = yes, 0 = no).

**Metric used here:** ROC AUC (higher is better).

## Data
| File | Rows | Purpose |
|---|---|---|
| `train_Df64byy.csv` | 50,882 | Training data with `Response` |
| `test_YCcRUnU.csv` | 21,805 | Customers to predict |

Features cover city and region, accommodation, ages, health indicator, existing policy, recommended policy and premium. About 24% of training customers showed interest.

## Method
- Treat a missing holding policy as no policy, and label a missing health indicator as its own category.
- Add age gap, premium per age, region count and premium compared with the policy category average.
- Compare logistic regression, Random Forest, Gradient Boosting and an ensemble with 5-fold cross-validation.
- Train the best model on all data and predict probabilities.

## Results
| Model | ROC AUC |
|---|---|
| Gradient Boosting | 0.671 |
| Ensemble (Random Forest + Gradient Boosting) | 0.669 |
| Random Forest | 0.637 |
| Logistic regression | 0.625 |

These are cross-validation scores, not leaderboard scores.

## How to run (Google Colab)
1. Upload `health_insurance_lead.ipynb` and the two CSV files.
2. Click **Runtime → Run all**.
3. Download `my_submission.csv`.

Libraries: pandas, numpy, matplotlib, seaborn, scikit-learn.
