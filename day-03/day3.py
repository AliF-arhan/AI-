# Training the model on multiple inputs
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split as tts
from sklearn.metrics import mean_absolute_error
import pandas as pd

data = {
    "Age": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 2, 4, 6, 8, 3],
    "Mileage": [
        10000, 20000, 35000, 40000, 60000,
        70000, 85000, 95000, 110000, 125000,
        15000, 55000, 80000, 105000, 30000
    ],
    "Condition": [10, 9, 9, 8, 8, 7, 7, 6, 5, 4, 10, 7, 6, 5, 9],
    "Price": [
        30000, 28000, 26500, 24000, 22500,
        20500, 19000, 17000, 14500, 12000,
        29000, 23000, 19500, 15500, 27000
    ]
}


new_car = pd.DataFrame({
    "Age": [4],
    "Mileage": [45000],
    "Condition": [8]
})


df = pd.DataFrame(data)
print(df)
X = df[["Age", "Mileage", "Condition"]]
Y = df["Price"]

X_train, X_test, Y_train,  Y_test = tts(
    X,Y,
    random_state=42,
    test_size=0.2,
)
model = LinearRegression()
model.fit(X_train, Y_train)
predictions = model.predict(X_test)
new_car_price = model.predict(new_car)

print("Test predictions:", predictions)
print("Predicted price for new car:", new_car_price[0])

error = mean_absolute_error(Y_test, predictions)
print("Mean Absolute Error:", error)


