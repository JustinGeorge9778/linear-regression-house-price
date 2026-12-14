# Task 3: Linear Regression – House Price Prediction

## Objective
Implement simple and multiple linear regression to predict house prices.

## Tools
Python, Pandas, Scikit-learn, Matplotlib

## Dataset
`Housing.csv` – 545 houses with 12 features (area, bedrooms, bathrooms, stories, parking, etc.) and the target `price`.

## Steps
1. **Preprocessing** – no missing values; converted yes/no columns to 1/0 and one-hot encoded `furnishingstatus`.
2. **Train-test split** – 80% train, 20% test.
3. **Model fitting** – `LinearRegression` from `sklearn.linear_model`:
   - Simple: `price ~ area`
   - Multiple: `price ~ all features`
4. **Evaluation** – MAE, MSE and R².
5. **Plots** – regression line, actual vs predicted, residuals, coefficients.

## Results (test set)
| Model | MAE | R² |
|---|---|---|
| Simple (area) | 1,474,748 | 0.273 |
| Multiple (all features) | 970,043 | 0.653 |

## Coefficient Interpretation
- **Simple model:** each extra sq ft of area adds about 426 to the price.
- **Multiple model:** bathrooms (+1.09M), air conditioning (+791K), hot water heating (+685K) and preferred area (+630K) have the largest positive effects. Unfurnished houses are about 414K cheaper than furnished ones.

## Files
- `linear_regression.py` – full code
- `Housing.csv` – dataset

## Run
```bash
pip install pandas numpy scikit-learn matplotlib
python linear_regression.py
```
