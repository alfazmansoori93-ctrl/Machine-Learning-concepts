import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression

# LINEAR REGRESSION

X = np.array([1,2,3,4,5,6,7,8,9,10]).reshape(-1,1)
y = np.array([35000,40000,45000,50000,60000,
              65000,70000,78000,85000,95000])

model = LinearRegression()
model.fit(X, y)

print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)

prediction = model.predict([[6.5]])
print("Predicted Salary:", prediction[0])

plt.scatter(X, y, color='blue')
plt.plot(X, model.predict(X), color='red')
plt.xlabel("Experience")
plt.ylabel("Salary")
plt.title("Linear Regression")
plt.show()

