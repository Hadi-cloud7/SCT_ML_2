# 🚀 How to Run the Customer Clustering UI

## Quick Start

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Launch the Dashboard
```bash
streamlit run app.py
```

The dashboard will automatically open in your default web browser at `http://localhost:8501`

## Features

### 📈 Overview Tab
- View dataset statistics
- See data preview
- Check summary metrics (total customers, average age, income, spending)

### 🎯 Clustering Tab
- Interactive K-means clustering visualization
- Elbow method graph to determine optimal clusters
- Cluster distribution chart
- Scatter plot showing customer segments with centroids

### 📊 Analysis Tab
- Detailed breakdown of each cluster
- Customer count per cluster
- Average metrics (age, income, spending score)
- Gender distribution with pie charts

### 💾 Export Tab
- Download clustered data as CSV
- Download cluster summary report
- View summary statistics table

## Sidebar Controls

**Configuration Options:**
- Upload your own CSV file (or use default Mall_Customers.csv)
- Adjust number of clusters (2-10)
- Select X-axis feature for visualization
- Select Y-axis feature for visualization

## Tips

1. **Change Cluster Count**: Use the slider in the sidebar to experiment with different numbers of clusters
2. **Custom Features**: Select different features from the dropdowns to analyze various customer attributes
3. **Upload Data**: Click "Browse files" to analyze your own customer dataset
4. **Export Results**: Use the Export tab to download your analysis

## Troubleshooting

**Port Already in Use:**
```bash
streamlit run app.py --server.port 8502
```

**Browser Doesn't Open:**
Manually navigate to `http://localhost:8501`

**Module Not Found:**
```bash
pip install streamlit
```

## Stop the Server
Press `Ctrl + C` in the terminal to stop the Streamlit server.

Enjoy your interactive clustering dashboard! 🎉
