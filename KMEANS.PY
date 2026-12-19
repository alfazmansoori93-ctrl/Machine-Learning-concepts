
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# Create dataset
X, y = make_blobs(
    n_samples=100,
    centers=3,
    random_state=42
)

# Train K-Means
model = KMeans(n_clusters=3, random_state=42, n_init=10)
model.fit(X)

# Get clusters
labels = model.predict(X)

# Display graph
plt.scatter(X[:, 0], X[:, 1], c=labels)
plt.scatter(
    model.cluster_centers_[:, 0],
    model.cluster_centers_[:, 1],
    marker="X",
    s=200
)
plt.title("K-Means Clustering")
plt.show()
