import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import seaborn as sns

# Load the data
df = pd.read_csv('Mall_Customers.csv')

print("Dataset Overview:")
print(df.head())
print(f"\nDataset shape: {df.shape}")
print(f"\nColumn names: {df.columns.tolist()}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nBasic statistics:\n{df.describe()}")

# Select features for clustering (Annual Income and Spending Score)
X = df[['Annual Income (k$)', 'Spending Score (1-100)']].values

# Determine optimal number of clusters using Elbow Method
wcss = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Plot Elbow Method
plt.figure(figsize=(10, 6))
plt.plot(K_range, wcss, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (k)', fontsize=12)
plt.ylabel('WCSS (Within-Cluster Sum of Squares)', fontsize=12)
plt.title('Elbow Method for Optimal k', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('elbow_method.png', dpi=300, bbox_inches='tight')
print("\n✓ Elbow method plot saved as 'elbow_method.png'")

# Apply K-means with optimal k=5 (based on typical elbow point)
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', random_state=42, n_init=10)
y_pred = kmeans.fit_predict(X)

# Add cluster labels to dataframe
df['Cluster'] = y_pred

# Visualize the clusters
plt.figure(figsize=(12, 8))
colors = ['red', 'blue', 'green', 'cyan', 'magenta']

for i in range(optimal_k):
    cluster_data = X[y_pred == i]
    plt.scatter(cluster_data[:, 0], cluster_data[:, 1], 
                s=100, c=colors[i], label=f'Cluster {i+1}', alpha=0.6, edgecolors='black')

# Plot centroids
centroids = kmeans.cluster_centers_
plt.scatter(centroids[:, 0], centroids[:, 1], 
            s=300, c='yellow', marker='*', edgecolors='black', linewidths=2, label='Centroids')

plt.xlabel('Annual Income (k$)', fontsize=12)
plt.ylabel('Spending Score (1-100)', fontsize=12)
plt.title('Customer Segments - K-Means Clustering', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('customer_clusters.png', dpi=300, bbox_inches='tight')
print("✓ Cluster visualization saved as 'customer_clusters.png'")

# Analyze clusters
print(f"\n{'='*60}")
print("CLUSTER ANALYSIS")
print(f"{'='*60}")

for i in range(optimal_k):
    cluster_customers = df[df['Cluster'] == i]
    print(f"\n--- Cluster {i+1} ({len(cluster_customers)} customers) ---")
    print(f"  Average Age: {cluster_customers['Age'].mean():.1f} years")
    print(f"  Average Annual Income: ${cluster_customers['Annual Income (k$)'].mean():.1f}k")
    print(f"  Average Spending Score: {cluster_customers['Spending Score (1-100)'].mean():.1f}/100")
    print(f"  Gender Distribution: {cluster_customers['Gender'].value_counts().to_dict()}")

# Save clustered data
df.to_csv('customers_with_clusters.csv', index=False)
print(f"\n✓ Clustered data saved as 'customers_with_clusters.csv'")

# Customer segment interpretation
print(f"\n{'='*60}")
print("CUSTOMER SEGMENT INSIGHTS")
print(f"{'='*60}")
segment_names = {
    0: "Target Group (High Income, High Spending)",
    1: "Careful Spenders (High Income, Low Spending)",
    2: "Standard Customers (Medium Income, Medium Spending)",
    3: "Sensible Customers (Low Income, High Spending)",
    4: "Budget Conscious (Low Income, Low Spending)"
}

for i in range(optimal_k):
    cluster_data = df[df['Cluster'] == i]
    avg_income = cluster_data['Annual Income (k$)'].mean()
    avg_spending = cluster_data['Spending Score (1-100)'].mean()
    
    print(f"\nCluster {i+1}: {len(cluster_data)} customers")
    print(f"  Profile: Income=${avg_income:.0f}k, Spending={avg_spending:.0f}/100")

print(f"\n{'='*60}")
print("Clustering complete! Check the generated files for visualizations.")
print(f"{'='*60}")
