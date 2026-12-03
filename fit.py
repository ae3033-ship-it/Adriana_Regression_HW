import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

df = pd.read_csv("used_car_sales.csv")

train_df, test_df = train_test_split(df, test_size=0.30, random_state=42)

print(f"train_df rows: {len(train_df)}")
print(f"train_df mean Sale_Price: {train_df['Sale_Price'].mean():.2f}")
print(f"test_df rows: {len(test_df)}")
print(f"test_df mean Sale_Price: {test_df['Sale_Price'].mean():.2f}")

model_full = smf.ols(
    "Sale_Price ~ Mileage_K + Age_Years + Horsepower + Accident + Num_Owners",
    data=train_df,
).fit()

print(model_full.summary())

for name in model_full.params.index:
    print(f"coefficient {name}: {model_full.params[name]:.2f}")
    print(f"p-value {name}: {model_full.pvalues[name]:.4f}")

print(f"training R-squared: {model_full.rsquared:.3f}")
print(f"training adjusted R-squared: {model_full.rsquared_adj:.3f}")

model_v1 = smf.ols(
    "Sale_Price ~ Mileage_K + Age_Years + Horsepower + Accident",
    data=train_df,
).fit()

print(model_v1.summary())

for name in model_v1.params.index:
    print(f"model_v1 coefficient {name}: {model_v1.params[name]:.2f}")
    print(f"model_v1 p-value {name}: {model_v1.pvalues[name]:.4f}")

print(f"model_v1 training R-squared: {model_v1.rsquared:.3f}")
print(f"model_v1 training adjusted R-squared: {model_v1.rsquared_adj:.3f}")

y_test = test_df["Sale_Price"]
baseline_pred = pd.Series(train_df["Sale_Price"].mean(), index=test_df.index)
model_v1_pred = model_v1.predict(test_df)

baseline_r2 = r2_score(y_test, baseline_pred)
baseline_rmse = root_mean_squared_error(y_test, baseline_pred)
model_v1_r2 = r2_score(y_test, model_v1_pred)
model_v1_rmse = root_mean_squared_error(y_test, model_v1_pred)

print(f"Baseline test R-squared: {baseline_r2:.3f}")
print(f"Baseline test RMSE: {baseline_rmse:.2f}")
print(f"model_v1 test R-squared: {model_v1_r2:.3f}")
print(f"model_v1 test RMSE: {model_v1_rmse:.2f}")

baseline_mean = train_df["Sale_Price"].mean()
span_values = [
    y_test.min(),
    y_test.max(),
    model_v1_pred.min(),
    model_v1_pred.max(),
    baseline_mean,
]
pad = 2000
axis_min = min(span_values) - pad
axis_max = max(span_values) + pad

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(
    y_test,
    model_v1_pred,
    label=f"Test R² = {model_v1_r2:.3f}, RMSE = ${model_v1_rmse:,.0f}",
    zorder=3,
)
ax.plot(
    [axis_min, axis_max],
    [axis_min, axis_max],
    linestyle="--",
    color="gray",
    label="Perfect Prediction",
)
ax.axhline(
    baseline_mean,
    linestyle=":",
    color="tab:orange",
    label=(
        f"Baseline (Mean = ${baseline_mean:,.0f}, "
        f"RMSE = ${baseline_rmse:,.0f})"
    ),
)
dollar_formatter = FuncFormatter(lambda value, _pos: f"${value:,.0f}")
ax.xaxis.set_major_formatter(dollar_formatter)
ax.yaxis.set_major_formatter(dollar_formatter)
ax.set_xlim(axis_min, axis_max)
ax.set_ylim(axis_min, axis_max)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("Actual Sale Price ($)")
ax.set_ylabel("Predicted Sale Price ($)")
ax.set_title("Predicted vs Actual Sale Price on Unseen Test Cars")
ax.legend()
fig.tight_layout()
fig.savefig("predicted_vs_actual.png", dpi=300)
plt.close(fig)

auction_df = pd.read_csv("auction_lots.csv")


def _row_frame(car_row):
    row_df = pd.DataFrame([car_row.to_dict()])
    for col in row_df.columns:
        numeric = pd.to_numeric(row_df[col], errors="coerce")
        if numeric.notna().all():
            row_df[col] = numeric
    return row_df


def should_buy(car_row, model, recon_cost=1500):
    predicted_price = float(model.predict(_row_frame(car_row)).iloc[0])
    return car_row["Auction_Price"] + recon_cost < predicted_price


first_lot = auction_df.iloc[0]
first_predicted_price = float(model_v1.predict(_row_frame(first_lot)).iloc[0])
first_total_cost = first_lot["Auction_Price"] + 1500
first_decision = "buy" if should_buy(first_lot, model_v1) else "pass"

print(f"Lot: {int(first_lot['Lot'])}")
print(f"predicted price: {first_predicted_price:.2f}")
print(f"auction price + 1500: {first_total_cost:.2f}")
print(f"decision: {first_decision}")

train_mean_price = train_df["Sale_Price"].mean()
baseline_profits = []
model_v1_profits = []

for _, row in auction_df.iterrows():
    profit = row["Later_Sale_Price"] - row["Auction_Price"] - 1500
    if row["Auction_Price"] + 1500 < train_mean_price:
        baseline_profits.append(profit)
    if should_buy(row, model_v1):
        model_v1_profits.append(profit)


def report_rule(label, profits):
    bought = len(profits)
    losers = sum(profit < 0 for profit in profits)
    total_profit = sum(profits)
    average_profit = total_profit / bought
    print(f"{label} cars bought: {bought} out of 40")
    print(f"{label} money-losing cars bought: {losers}")
    print(f"{label} total profit: {total_profit:.2f}")
    print(f"{label} average profit per car bought: {average_profit:.2f}")


report_rule("Baseline", baseline_profits)
report_rule("model_v1", model_v1_profits)
