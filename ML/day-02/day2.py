from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


# Training Set:
hours = [
    [1], [2], [3], [4], [5],
    [6], [7], [8], [9], [10]
]
marks = [
    30, 42, 45, 55, 61,
    67, 74, 79, 85, 91
]

# We have split our dataset into 2 categories:
# 80% would be used to train the model and the rest 20% would be used to test the model.

# train_test_split is the function that splits the data
# X_train : hours data on which the model is trained [1-8]
# X_test : hours on which we will test the model [9,10]
# y_train: marks on which the model is trained
# y_test: marks on which the model is tested
# test_size = 0.2  meaning 20% is used for testing and random_state=42 is a fixed line of code.
X_train, X_test, y_train, y_test = train_test_split(
    hours,
    marks,
    test_size=0.2,
    random_state=42
)

# We create our own model
model = LinearRegression()

# Train the model on our training data
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Actual marks:", y_test)
print("Predicted marks:", predictions)

# Actual data is compared with the predicted data
mae = mean_absolute_error(y_test, predictions)

print("Mean Absolute Error:", mae)


# My example:
# Training Sets
carAge = [[1], [2], [3], [4], [5], [6], [7]]
carPrice = [2000, 1900, 1600, 1000, 900, 500, 100]

# Data splitted
x2_train, x2_test, y2train, actualPrices = train_test_split(
    carAge,
    carPrice,
    test_size=0.2,
    random_state=42
)

# Create the model
model2 = LinearRegression()

# Train the model on training data:
model2.fit(x2_train, y2train)

# Test the data:
predictions2 = model2.predict(x2_test)

# Print the actual values:
print(f'Actual prices: {actualPrices}')
print(f'Predicted Prices: {predictions2}')

# Evaluate the error:
mae2 = mean_absolute_error(actualPrices, predictions2)
print(f"Mean absolute error = {mae2}")



# Overfitting
print("MODEL COMPARISONS")
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# We create two models:
# This one is our linear regression one
linear_model = LinearRegression()
# This is the decision tree or simply tree model
tree_model = DecisionTreeRegressor(random_state=42)

# We train both the models on the tarining data
linear_model.fit(X_train, y_train)
tree_model.fit(X_train, y_train)

for name, current_model in [
    # Check each model separately so we can compare their results.
    ("Linear Regression", linear_model),
    ("Decision Tree", tree_model)
]:
    # Predict the marks for the training data and the test data.
    # Training data shows how well the model learned; test data checks how it
    # performs on data it did not train on.
    train_predictions = current_model.predict(X_train)
    test_predictions = current_model.predict(X_test)

    # Measure the average difference between actual marks and predicted marks.
    # A smaller MAE means the predictions are closer to the actual values.
    train_error = mean_absolute_error(
        y_train, train_predictions
    )

    test_error = mean_absolute_error(
        y_test, test_predictions
    )

    # Print the model name and its errors so the results are easy to compare.
    print(name)
    print("Training MAE:", train_error)
    print("Testing MAE:", test_error)
    print()
