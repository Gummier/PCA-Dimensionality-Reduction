# pca_iris.py
# Authors: Thakoon Wongka-in, Adulwich Sangkadit
# Project: Principal Component Analysis (PCA) for Dimensionality Reduction on the Iris Dataset

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# 1️⃣ Load the Iris dataset
iris = datasets.load_iris()
X = iris.data  # features (4)
y = iris.target  # labels (3 classes)
target_names = iris.target_names    

# 2️⃣ Standardize the data
X_std = StandardScaler().fit_transform(X)

# 3️⃣ Apply PCA to reduce 4D → 2D
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_std)

# 4️⃣ Explained variance
explained_variance = pca.explained_variance_ratio_
print("Explained variance by each principal component:")
for i, var in enumerate(explained_variance, start=1):
    print(f"  PC{i}: {var:.4f}")

print(f"\nTotal variance retained: {sum(explained_variance):.4f}")

# 5️⃣ Convert to DataFrame for easy handling
pca_df = pd.DataFrame(data=X_pca, columns=["PC1", "PC2"])
pca_df["Target"] = y

# 6️⃣ Visualize the results
plt.figure(figsize=(8,6))
colors = ['red', 'green', 'blue']

for color, i, target_name in zip(colors, [0, 1, 2], target_names):
    plt.scatter(
        pca_df.loc[pca_df['Target'] == i, 'PC1'],
        pca_df.loc[pca_df['Target'] == i, 'PC2'],
        color=color,
        alpha=0.7,
        label=target_name
    )

plt.title('PCA of Iris Dataset (2 Components)')
plt.xlabel(f'Principal Component 1 ({explained_variance[0]*100:.2f}% variance)')
plt.ylabel(f'Principal Component 2 ({explained_variance[1]*100:.2f}% variance)')
plt.legend()
plt.grid(True)
plt.show()
