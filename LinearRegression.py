import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
data ={
    'Experience': [1, 2, 3, 4, 5],
    'Salary': [30000, 35000, 40000, 45000,55000]

}
df=pd.DataFrame(data)
x=df[['Experience']]
y=df['Salary']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
mse=mean_squared_error(x_test,y_pred)
print("Mean Squared Error:", mse)
plt.scatter(x_train,y_train,color='blue',label='Training Data')
plt.scatter(x_test,y_test,color='red',label='Testing Data')
plt.scatter(x_test,y_pred,color='green',label='Predicted Line')
x_full=np.linspace(x.values.min(), x.values.max(),100).reshape(-1,1)
y_full=model.predict(x_full)
plt.plot(x_full,y_full,color='black',label='Regression Line')
plt.xlabel('Experience')
plt.ylabel('Salary')
plt.title('Experience vs Salary')
plt.legend()
plt.show()
