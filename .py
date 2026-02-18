import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor




df = pd.read_csv("E:\\restaurant rating prediction\\zomato.csv", encoding='latin-1')

print("Dataset Shape:", df.shape)
print(df.head())


columns_to_drop = [
    'Restaurant ID',
    'Restaurant Name',
    'Address',
    'Locality',
    'Locality Verbose',
    'Longitude',
    'Latitude',
    'Currency',
    'Rating color',
    'Rating text'
]

df.drop(columns=columns_to_drop, inplace=True, errors='ignore')


df = df[df['Aggregate rating'] > 0]

df['Cuisines'].fillna("Unknown", inplace=True)



binary_columns = ['Has Table booking', 'Has Online delivery', 'Is delivering now', 'Switch to order menu']

for col in binary_columns:
    if col in df.columns:
        df[col] = df[col].map({'Yes': 1, 'No': 0})


label_encoder = LabelEncoder()

categorical_columns = ['City', 'Cuisines', 'Country Code']

for col in categorical_columns:
    if col in df.columns:
        df[col] = label_encoder.fit_transform(df[col])



X = df.drop('Aggregate rating', axis=1)
y = df['Aggregate rating']



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)


dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)


rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)



def evaluate_model(name, y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print(f"\n{name} Results:")
    print("MSE :", mse)
    print("RMSE:", rmse)
    print("R2  :", r2)

evaluate_model("Linear Regression", y_test, y_pred_lr)
evaluate_model("Decision Tree", y_test, y_pred_dt)
evaluate_model("Random Forest", y_test, y_pred_rf)



importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\nTop Influential Features:")
print(importance.head(10))

# Plot Feature Importance
plt.figure(figsize=(10,6))
sns.barplot(x='Importance', y='Feature', data=importance.head(10))
plt.title("Top 10 Important Features Affecting Ratings")
plt.show()