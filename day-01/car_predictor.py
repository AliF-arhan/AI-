from sklearn.linear_model import LinearRegression

# Training examples
ages = [[1], [2], [3], [4], [5]]
prices = [28000, 26000, 24000, 22000, 20000]

# Create the model
model = LinearRegression()

# Train the model
model.fit(ages, prices)

# Make a prediction
prediction = model.predict([[6]])

print("Predicted price:", prediction[0])


# Challenge A: Predict the prices of cars aged 7, 8 and 10 years using one call to model.predict().
prediction = model.predict([[7], [8], [10]])
for price in prediction:
    print(f'Price = {price}')

# Challenge B : Create a new dataset containing a student's hours of study and exam marks.
# Data:
studyHours = [[1],[2],[3],[4],[5]]
marks = [35, 45, 55, 65, 75]
# Create the model:
model2 = LinearRegression()
# Train the model:
model2.fit(studyHours, marks)
# Make Predictions
prediction2 = model2.predict([[6]])
print(f"Marks = {prediction2[0]}")
