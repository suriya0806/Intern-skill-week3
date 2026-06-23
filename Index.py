import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("Iris.csv")

# Features
X = df[['SepalLengthCm', 'SepalWidthCm',
        'PetalLengthCm', 'PetalWidthCm']]

# K-Means Clustering
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X)

# True Labels
le = LabelEncoder()
true_labels = le.fit_transform(df['Species'])

# Visualization
plt.scatter(df['PetalLengthCm'],
            df['PetalWidthCm'],
            c=clusters,
            cmap='rainbow')

plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.title("Iris Flower Clustering")
plt.show()

# Comparison
comparison = pd.DataFrame({
    "Actual Label": true_labels,
    "Predicted Cluster": clusters
})

print(comparison.head(10))
