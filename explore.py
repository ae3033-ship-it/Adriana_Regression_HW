import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.float_format", lambda x: f"{x:.4f}")

df = pd.read_csv("used_car_sales.csv")

print(df.shape)
print(df.isnull().sum())
print(df.describe())
print(df["Accident"].value_counts())

plt.figure()
plt.scatter(df["Mileage_K"], df["Sale_Price"])
plt.xlabel("Mileage_K")
plt.ylabel("Sale_Price")
plt.tight_layout()
plt.savefig("scatter.png")
plt.close()
