import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,accuracy_score
)


path="C:/Users/Ayyanar.R/OneDrive/Desktop/health_project/clean_data/project_clean_data.xlsx"

project_data=pd.read_excel(path)
print(project_data.shape)
print(project_data.isnull().sum())

x=project_data[['age','sex','bmi','children','smoker','region']]
x = pd.get_dummies(x, columns=['sex', 'smoker', 'region'], dtype=int)


import numpy as np

cols = ['age', 'bmi', 'children']

for col in cols:
    project_data.loc[project_data[col] < 0, col] = np.nan

for col in cols:
    project_data[col] = project_data[col].fillna(project_data[col].median())
y=project_data['charges']

x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=42,test_size=0.2,)


model=LinearRegression()

actual_data=model.fit(X=x_train,y=y_train)

pre_data=model.predict(x_test)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("MAE:", mean_absolute_error(y_test, pre_data))

print("MSE:", mean_squared_error(y_test, pre_data))

print("RMSE:", np.sqrt(mean_squared_error(y_test, pre_data)))

print("R2 Score:", r2_score(y_test, pre_data))


from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

rf_model.fit(x_train,y_train)

random_pre_data=rf_model.predict(x_test)

print("MAE:", mean_absolute_error(y_test,random_pre_data))

from sklearn.ensemble import GradientBoostingRegressor

gb_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=2,
    random_state=42
)

gb_model.fit(x_train ,y_train)

gb_pred = gb_model.predict(x_test)


print("MAE:", mean_absolute_error(y_test,gb_pred))
importance = pd.DataFrame({
    'Feature': x_train.columns,
    'Importance': model.coef_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

print(importance.round())

com=pd.DataFrame({
    "actual_o/p":y_test,
    "predict_o/p":pre_data
})
print(com.head(30).round())

comparison = pd.DataFrame({
    'Actual': y_test,
    'Predicted': pre_data
})

comparison['Error'] = (
    comparison['Actual'] - comparison['Predicted']
)

comparison['Absolute_Error'] = (
    comparison['Error'].abs()
)

print(comparison.sort_values(
    by='Absolute_Error',
    ascending=False
).head(10).round())

