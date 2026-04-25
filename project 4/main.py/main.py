import pandas as pd

df = pd.read_excel("Processed_Flipdata.csv.xlsx")
print(df.head())
print(df.info())
print(df.shape)
print(df.describe())
print(df.isnull().sum())
import seaborn as sns
import matplotlib.pyplot as plt

sns.histplot(df['Prize'], kde=True)
plt.show()
df.columns = df.columns.str.strip().str.lower()
sns.scatterplot(x=df['ram'], y=df['prize'])
plt.title("RAM vs Price")
plt.xlabel("RAM (GB)")
plt.ylabel("Price")
plt.show()
sns.scatterplot(x=df['battery_'], y=df['prize'])
plt.title("Battery vs Price")
plt.xlabel("Battery (mAh)")
plt.ylabel("Price")
plt.show()
df = df.dropna() 
df = pd.get_dummies(df, drop_first=True)
sns.boxplot(x=df['prize'])
plt.show()
corr = df.corr()
sns.heatmap(corr, cmap="coolwarm")
plt.show()
X = df.drop('prize', axis=1)
y = df['Prize']

from sklearn.feature_selection import SelectKBest, f_regression

selector = SelectKBest(score_func=f_regression, k=10)
X_new = selector.fit_transform(X, y)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor()
model.fit(X_train, y_train)
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

y_pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
import matplotlib.pyplot as plt

importance = model.feature_importances_
features = X.columns

plt.barh(features, importance)
plt.show()
