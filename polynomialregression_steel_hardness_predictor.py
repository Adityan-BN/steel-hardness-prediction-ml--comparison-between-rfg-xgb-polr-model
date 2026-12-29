import pandas as pd
import numpy as np
import matplotlib.pyplot as mp
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.model_selection import GridSearchCV,train_test_split
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error,root_mean_squared_error
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.pipeline import make_pipeline
import math


df=pd.read_csv("steel.csv")
x = df[[
    "Tempering time (s)", "Tempering temperature (ºC)", "C (%wt)", "Mn (%wt)", "P (%wt)", "S (%wt)", "Si (%wt)", "Ni (%wt)", "Cr (%wt)", "Mo (%wt)", "V (%wt)",
    "Al (%wt)","Cu (%wt)"

    ]]

y = df["Final hardness (HRC) - post tempering"]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=make_pipeline(
    StandardScaler(),
    PolynomialFeatures(degree=3,include_bias=False),
    StandardScaler(),
    Ridge(fit_intercept=True)
)
param_grid = {
    "ridge__alpha":[0.001,0.01,0.1,1,10,100]
}
grid=GridSearchCV(
    estimator=model,
    param_grid=param_grid ,
    cv=5,
    scoring="r2",
    error_score="raise"
)
grid.fit(x_train,y_train)
print("cross validation r2 score is",grid.best_score_)
y_pred=grid.predict(x_test)
print("test r2 score is ",r2_score(y_test,y_pred))
print("test mean absolute error is ",mean_absolute_error(y_test,y_pred))
print("test mean squared error ",mean_squared_error(y_test,y_pred))
print("test root mean squared error is ",root_mean_squared_error(y_test,y_pred))

a=pd.Series(y_test,index=x_test.index,name="hardness")
b=pd.Series(y_pred,index=x_test.index,name="predicted hardness")
f=pd.concat([x_test,a,b,],axis=1)
f["residual"] = f["hardness"] - f["predicted hardness"]
q3=f["residual"].quantile(0.75)
q1=f["residual"].quantile(0.25)
iqr=q3-q1
lower = q1-1.5*iqr
upper=q3+1.5*iqr
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
print("outliers occur at",f["residual"][(f["residual"]<lower)|(f["residual"]>upper)])
r=y_pred-y_test

mp.figure(figsize=(7,7))
mp.scatter(y_pred,r)
mp.xlabel("predicted hardness")
mp.ylabel("residual")
mp.axhline(0,linestyle='--',color='red')
mp.title("predicted hardness vs residual")
mp.show()

mp.figure(figsize=(7,8))
mp.scatter(y_test,y_pred)
mp.xlabel(" hardness")
mp.ylabel("predicted hardness")
mp.title("hardness vs predicted hardness")
mp.show()