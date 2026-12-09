import pandas as pd

data = {
    "Age": [22, 25, 28, 35, 40, 45, 30, 32, 50, 23,
            38, 42, 27, 48, 33, 29, 55, 36, 24, 44,
            31, 39, 26, 46, 34, 41, 21, 52, 37, 43],

    "Income": [30000, 35000, 45000, 80000, 90000,
               100000, 55000, 65000, 110000, 32000,
               85000, 95000, 40000, 105000, 70000,
               48000, 120000, 75000, 33000, 98000,
               60000, 88000, 42000, 102000, 72000,
               92000, 28000, 115000, 82000, 97000],

    "Visits": [2, 3, 3, 8, 9, 10, 5, 6, 11, 2,
               8, 9, 3, 10, 7, 4, 12, 7, 2, 9,
               6, 8, 3, 10, 7, 9, 1, 11, 8, 9],

     "PreviousPurchases": [0, 0, 1, 1, 1, 1, 0, 1, 1, 0,
                           1, 1, 0, 1, 1, 0, 1, 1, 0, 1,
                           1, 1, 0, 1, 1, 1, 0, 1, 1, 1],

    "Purchased": [0, 0, 0, 1, 1, 1, 0, 1, 1, 0,
                  1, 1, 0, 1, 1, 0, 1, 1, 0, 1,
                  1, 1, 0, 1, 1, 1, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

# print(df) # prints the entire DataFrame
# print(df.head()) # prints the first 5 rows of the DataFrame
# print(df.info()) # prints information about the DataFrame, including the number of non-null entries and data types
# print(df["Purchased"].value_counts()) # prints the count of unique values in the "Purchased" column


from sklearn.model_selection import train_test_split

X = df[["Age", "Income", "Visits", "PreviousPurchases"]] # features
y = df["Purchased"] # target variable

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# print("Training records: \n", (X_train)) # prints the training records
# print("Testing records: \n", (X_test)) # prints the testing records


from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score

# Define the models to be evaluated
models = {
    # Logistic Regression: A linear model for binary classification
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression()
    ),
     # Decision Tree: A non-linear model that splits the data into branches based on feature values
    "Decision Tree": DecisionTreeClassifier(
        max_depth=3,
        random_state=42
    ),
    # Random Forest: An ensemble model that combines multiple decision trees to improve accuracy and reduce overfitting
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        random_state=42
    ),
    # K-Nearest Neighbors (KNN): A non-parametric model that classifies data points based on the majority class of their nearest neighbors
    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=3)
    ),
    "SVM": make_pipeline(
        StandardScaler(),
        SVC(kernel="linear", random_state=42)
    )
}

results = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    results[name] = accuracy

    print(name, "Accuracy:", accuracy)



# Plot the results
import matplotlib.pyplot as plt

model_names = list(results.keys())
accuracies = list(results.values())


plt.figure(figsize=(9, 5))

plt.bar(model_names, accuracies)

plt.title("ML Model Accuracy Comparison")
plt.xlabel("Machine Learning Algorithms")
plt.ylabel("Accuracy")

plt.ylim(0, 1)
plt.xticks(rotation=20)

plt.show()

# Predicting for new customers
new_customers = pd.DataFrame({
    "Age": [26, 40, 33],
    "Income": [40000, 95000, 70000],
    "Visits": [3, 10, 7],
     "PreviousPurchases": [0, 1, 1]
})

for name, model in models.items():

    predictions = model.predict(new_customers)

    print("\n", name)

    for i, prediction in enumerate(predictions):

        if prediction == 1:
            print("Customer", i + 1, ": Likely to Purchase")

        else:
            print("Customer", i + 1, ": Unlikely to Purchase")



