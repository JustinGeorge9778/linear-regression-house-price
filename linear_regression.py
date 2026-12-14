"""
Task 3: Linear Regression - House Price Prediction
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

plt.close("all")  # clear any leftover figures from earlier runs

# ------------------------------------------------------------------
# 1. Import and preprocess the dataset
# ------------------------------------------------------------------
df = pd.read_csv(r"C:\Users\jg184\Downloads\Housing (1).csv")
print("Shape:", df.shape)
print("Missing values:", df.isna().sum().sum())
print("Duplicates:", df.duplicated().sum())

# Binary yes/no columns -> 1/0
binary_cols = ["mainroad", "guestroom", "basement", "hotwaterheating",
               "airconditioning", "prefarea"]
for c in binary_cols:
    df[c] = df[c].map({"yes": 1, "no": 0})

# furnishingstatus has 3 categories -> one-hot (drop_first avoids dummy trap)
df = pd.get_dummies(df, columns=["furnishingstatus"], drop_first=True, dtype=int)
X = df.drop(columns="price")
y = df["price"]

# ------------------------------------------------------------------
# 2. Train-test split (80/20)
# ------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")

def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{name:<28} MAE={mae:>12,.0f}  MSE={mse:>16,.0f}  "
          f"RMSE={np.sqrt(mse):>12,.0f}  R2={r2:.4f}")
    return mae, mse, r2

# ------------------------------------------------------------------
# 3a. SIMPLE linear regression: price ~ area
# ------------------------------------------------------------------
slr = LinearRegression().fit(X_train[["area"]], y_train)
y_pred_slr = slr.predict(X_test[["area"]])

print("\n=== Simple Linear Regression (area -> price) ===")
print(f"Intercept: {slr.intercept_:,.2f}")
print(f"Coefficient (area): {slr.coef_[0]:,.2f}  (price change per extra sq ft)")

# ------------------------------------------------------------------
# 3b. MULTIPLE linear regression: all features
# ------------------------------------------------------------------
mlr = LinearRegression().fit(X_train, y_train)
y_pred_mlr = mlr.predict(X_test)

# ------------------------------------------------------------------
# 4. Evaluation
# ------------------------------------------------------------------
print("\n=== Evaluation on TEST set ===")
evaluate("Simple (area)", y_test, y_pred_slr)
evaluate("Multiple (all features)", y_test, y_pred_mlr)
print("\n=== Evaluation on TRAIN set (check for overfitting) ===")
evaluate("Simple (area)", y_train, slr.predict(X_train[["area"]]))
evaluate("Multiple (all features)", y_train, mlr.predict(X_train))

# ------------------------------------------------------------------
# 5. Coefficients and interpretation
# ------------------------------------------------------------------
coef = pd.DataFrame({"feature": X.columns, "coefficient": mlr.coef_}) \
         .sort_values("coefficient", ascending=False)
print("\n=== Multiple Regression Coefficients ===")
print(f"Intercept: {mlr.intercept_:,.2f}")
print(coef.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

# Standardised coefficients (comparable importance across features)
Xs = (X_train - X_train.mean()) / X_train.std()
std_model = LinearRegression().fit(Xs, y_train)
std_coef = pd.Series(std_model.coef_, index=X.columns).sort_values()

# ------------------------------------------------------------------
# Multicollinearity: VIF  (VIF_j = 1 / (1 - R2_j))
# ------------------------------------------------------------------
vif = {}
for col in X.columns:
    others = X.drop(columns=col)
    r2_j = LinearRegression().fit(others, X[col]).score(others, X[col])
    vif[col] = 1 / (1 - r2_j)
vif = pd.Series(vif).sort_values(ascending=False)
print("\n=== Variance Inflation Factors ===")
print(vif.round(2).to_string())

# ------------------------------------------------------------------
# Plots (displayed, not saved; each figure is closed after showing)
# ------------------------------------------------------------------
# 1. Regression line (simple)
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.scatter(X_test["area"], y_test, alpha=0.6, label="Test data")
xs = np.linspace(X["area"].min(), X["area"].max(), 100).reshape(-1, 1)
ax.plot(xs, slr.predict(pd.DataFrame(xs, columns=["area"])), color="red",
        lw=2.5, label="Regression line")
ax.set_xlabel("Area (sq ft)"); ax.set_ylabel("Price")
ax.set_title("Simple Linear Regression: Price vs Area")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()
plt.close(fig)

# 2. Actual vs Predicted (multiple)
fig, ax = plt.subplots(figsize=(6.5, 6.5))
ax.scatter(y_test, y_pred_mlr, alpha=0.6)
lims = [min(y_test.min(), y_pred_mlr.min()), max(y_test.max(), y_pred_mlr.max())]
ax.plot(lims, lims, "r--", label="Perfect prediction")
ax.set_xlabel("Actual price"); ax.set_ylabel("Predicted price")
ax.set_title("Multiple Regression: Actual vs Predicted")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()
plt.close(fig)

# 3. Residual diagnostics (checks assumptions)
resid = y_test - y_pred_mlr
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(y_pred_mlr, resid, alpha=0.6)
axes[0].axhline(0, color="red", ls="--")
axes[0].set_xlabel("Predicted price"); axes[0].set_ylabel("Residual")
axes[0].set_title("Residuals vs Predicted (linearity / homoscedasticity)")
axes[1].hist(resid, bins=30, edgecolor="black")
axes[1].set_xlabel("Residual"); axes[1].set_title("Residual distribution (normality)")
fig.tight_layout()
plt.show()
plt.close(fig)

# 4. Standardised coefficients
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(std_coef.index, std_coef.values,
        color=["tab:green" if v > 0 else "tab:red" for v in std_coef.values])
ax.set_xlabel("Standardised coefficient (price change per 1 SD of feature)")
ax.set_title("Feature influence on price")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
plt.show()
plt.close(fig)

# 5. Correlation heatmap
fig, ax = plt.subplots(figsize=(9, 7.5))
corr = df.corr()
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
fig.colorbar(im); ax.set_title("Correlation matrix")
fig.tight_layout()
plt.show()
plt.close(fig)
