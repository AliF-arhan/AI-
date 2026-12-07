
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix)

# Features
X = [
    [0, 0],
    [1, 0],
    [0, 1],
    [2, 1],
    [3, 2],
    [4, 1],
    [1, 2],
    [2, 0],
    [5, 3],
    [0, 2]
]

# Target: 0 = Not spam, 1 = Spam
y = [0, 0, 0, 1, 1, 1, 1, 0, 1, 0]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create model
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, predictions)

print("Actual:", y_test)
print("Predicted:", predictions)
print("Accuracy:", accuracy)

new_email = [[3, 2]]

# result = model.predict(new_email)

# if result[0] == 1:
#     print("This email is SPAM!")
# else:
#     print("This email is NOT SPAM!")


# probabilities = model.predict_proba(new_email)
# print("Not Spam: ", probabilities[0][0])
# print("Spam: ", probabilities[0][1])

new_emails = [
    [0, 0],
    [3, 1],
    [5, 4]
]

prob = model.predict_proba(new_emails)
predictionsNew = model.predict(new_emails)
count = 0
for probability in prob:
    count+=1
    print(f"Not Spam probability of email-{count}: {probability[0]}")
    print(f"Spam probability of email-{count}: {probability[1]}")

