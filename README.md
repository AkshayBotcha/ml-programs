# ml-programs
# EXPERIMENT-5: DECISION TREE

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset (replace path with your CSV)
dataset = pd.read_csv("Data.csv")

# Display dataset
print(dataset.head())

# Encoding categorical data
le = LabelEncoder()
for col in dataset.columns:
    dataset[col] = le.fit_transform(dataset[col])

# Split into features and target
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# ID3 → entropy
model = DecisionTreeClassifier(criterion='entropy')
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))


# EXPERIMENT-9: CLUSTERING

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA

# Load dataset
dataset = pd.read_csv("Data.csv")

# Encoding categorical data
from sklearn.preprocessing import LabelEncoder
le_clust = LabelEncoder()
for col in dataset.columns[:-1]:
	if dataset[col].dtype == 'object':
		dataset[col] = le_clust.fit_transform(dataset[col])

# Select numeric features
X = dataset.iloc[:, :-1].values

# -------------------
# K-MEANS
# -------------------
kmeans = KMeans(n_clusters=3)
y_kmeans = kmeans.fit_predict(X)

plt.scatter(X[:, 0], X[:, 1], c=y_kmeans)
plt.title("K-Means Clustering")
plt.show()

# -------------------
# HIERARCHICAL
# -------------------
hc = AgglomerativeClustering(n_clusters=3)
y_hc = hc.fit_predict(X)

plt.scatter(X[:, 0], X[:, 1], c=y_hc)
plt.title("Hierarchical Clustering")
plt.show()

# -------------------
# PCA
# -------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

print("PCA Result:\n", X_pca)