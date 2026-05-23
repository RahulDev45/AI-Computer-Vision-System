import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# 🔹 Load data
data = np.loadtxt('data.txt')

X = data[:, :-1]
y = data[:, -1]


y = y - 1   # convert 1,2,3 → 0,1,2


data_combined = np.hstack((X, y.reshape(-1, 1)))
balanced_data = []

min_samples = int(min([sum(y == label) for label in np.unique(y)]))

for label in np.unique(y):
    class_data = data_combined[data_combined[:, -1] == label]

    selected = class_data[:min_samples]   # equal samples
    balanced_data.append(selected)

balanced_data = np.vstack(balanced_data)
np.random.shuffle(balanced_data)

# Split again
X = balanced_data[:, :-1]
y = balanced_data[:, -1]


X = X / np.max(X)

# 🔹 Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = SVC(kernel='linear', probability=True)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy * 100)