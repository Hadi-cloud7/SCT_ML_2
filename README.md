# Customer Clustering Analysis - Execution Guide

## Overview
This project uses K-means clustering to segment retail store customers based on their purchase history (Annual Income and Spending Score).

## Prerequisites
- Python 3.7 or higher installed
- pip (Python package manager)

## Step-by-Step Execution

### Step 1: Install Required Libraries
Open your terminal/command prompt and run:
```bash
pip install -r requirements.txt
```

This will install:
- pandas (data manipulation)
- numpy (numerical operations)
- matplotlib (visualization)
- scikit-learn (machine learning)
- seaborn (enhanced visualization)

### Step 2: Verify Data File
Make sure `Mall_Customers.csv` is in the same directory as the script.

### Step 3: Run the Clustering Script
Execute the main script:
```bash
python customer_clustering.py
```

### Step 4: Review the Output

#### Console Output
The script will display:
- Dataset overview and statistics
- Cluster analysis for each customer segment
- Average age, income, and spending score per cluster
- Gender distribution per cluster

#### Generated Files
After execution, you'll find these new files:

1. **elbow_method.png** - Graph showing optimal number of clusters
2. **customer_clusters.png** - Visual representation of customer segments
3. **customers_with_clusters.csv** - Original data with cluster assignments added

## Understanding the Results

### The 5 Customer Segments

**Cluster 1: Standard Customers (81 customers)**
- Average Income: $55k
- Average Spending: 50/100
- Strategy: Maintain engagement with regular promotions

**Cluster 2: Premium Target (39 customers)**
- Average Income: $87k
- Average Spending: 82/100
- Strategy: VIP programs, premium products, loyalty rewards

**Cluster 3: Young Spenders (22 customers)**
- Average Income: $26k
- Average Spending: 79/100
- Strategy: Credit options, installment plans, trendy products

**Cluster 4: Careful Wealthy (35 customers)**
- Average Income: $88k
- Average Spending: 17/100
- Strategy: Targeted campaigns, value propositions, exclusive offers

**Cluster 5: Budget Conscious (23 customers)**
- Average Income: $26k
- Average Spending: 21/100
- Strategy: Discounts, sales events, budget-friendly options

## Customization Options

### Change Number of Clusters
Edit line 35 in `customer_clustering.py`:
```python
optimal_k = 5  # Change this number
```

### Use Different Features
Edit line 17 to select different columns:
```python
X = df[['Age', 'Annual Income (k$)']].values  # Example: Age vs Income
```

### Adjust Visualization
Modify the plotting sections (lines 40-50 and 55-75) to customize colors, sizes, and labels.

## Troubleshooting

**Error: "No module named 'pandas'"**
- Solution: Run `pip install -r requirements.txt`

**Error: "File not found: Mall_Customers.csv"**
- Solution: Ensure the CSV file is in the same directory

**Error: "Python not recognized"**
- Solution: Make sure Python is installed and added to PATH

## Next Steps
1. Analyze the cluster visualizations
2. Review customer distribution in `customers_with_clusters.csv`
3. Develop targeted marketing strategies for each segment
4. Monitor cluster changes over time with new data

## Questions?
Review the generated visualizations and CSV file to understand your customer segments better!
