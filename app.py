import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from io import BytesIO

# Page configuration
st.set_page_config(page_title="Customer Clustering Dashboard", page_icon="🛍️", layout="wide")

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🛍️ Customer Clustering Dashboard</h1>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar
st.sidebar.header("⚙️ Configuration")

# File upload
uploaded_file = st.sidebar.file_uploader("Upload Customer Data (CSV)", type=['csv'])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    # Load default file
    try:
        df = pd.read_csv('Mall_Customers.csv')
        st.sidebar.success("✅ Using default Mall_Customers.csv")
    except:
        st.error("Please upload a CSV file or ensure Mall_Customers.csv exists in the directory.")
        st.stop()

# Display dataset info
st.sidebar.subheader("📊 Dataset Info")
st.sidebar.write(f"Total Customers: **{len(df)}**")
st.sidebar.write(f"Features: **{len(df.columns)}**")

# Clustering parameters
st.sidebar.subheader("🎯 Clustering Parameters")
n_clusters = st.sidebar.slider("Number of Clusters", min_value=2, max_value=10, value=5)

# Get numeric columns
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# Set default indices safely
default_x_idx = numeric_cols.index('Annual Income (k$)') if 'Annual Income (k$)' in numeric_cols else 0
default_y_idx = numeric_cols.index('Spending Score (1-100)') if 'Spending Score (1-100)' in numeric_cols else min(1, len(numeric_cols) - 1)

feature_x = st.sidebar.selectbox("X-Axis Feature", numeric_cols, index=default_x_idx)
feature_y = st.sidebar.selectbox("Y-Axis Feature", numeric_cols, index=default_y_idx)

# Main content tabs
tab1, tab2, tab3, tab4 = st.tabs(["📈 Overview", "🎯 Clustering", "📊 Analysis", "💾 Export"])

# Tab 1: Overview
with tab1:
    st.header("Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Customers", len(df))
    with col2:
        if 'Age' in df.columns:
            st.metric("Avg Age", f"{df['Age'].mean():.1f}")
    with col3:
        if 'Annual Income (k$)' in df.columns:
            st.metric("Avg Income", f"${df['Annual Income (k$)'].mean():.1f}k")
    with col4:
        if 'Spending Score (1-100)' in df.columns:
            st.metric("Avg Spending", f"{df['Spending Score (1-100)'].mean():.1f}/100")
    
    st.subheader("Data Preview")
    st.dataframe(df.head(10), use_container_width=True)
    
    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)

# Tab 2: Clustering
with tab2:
    st.header("K-Means Clustering Visualization")
    
    # Prepare data
    X = df[[feature_x, feature_y]].values
    
    # Elbow Method
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Elbow Method")
        wcss = []
        K_range = range(1, 11)
        
        for k in K_range:
            kmeans_temp = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
            kmeans_temp.fit(X)
            wcss.append(kmeans_temp.inertia_)
        
        fig1, ax1 = plt.subplots(figsize=(8, 5))
        ax1.plot(K_range, wcss, 'bo-', linewidth=2, markersize=8)
        ax1.axvline(x=n_clusters, color='red', linestyle='--', label=f'Selected k={n_clusters}')
        ax1.set_xlabel('Number of Clusters (k)', fontsize=11)
        ax1.set_ylabel('WCSS', fontsize=11)
        ax1.set_title('Elbow Method', fontsize=13, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        st.pyplot(fig1)
    
    # Perform clustering
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42, n_init=10)
    y_pred = kmeans.fit_predict(X)
    df['Cluster'] = y_pred
    
    with col2:
        st.subheader("Cluster Distribution")
        cluster_counts = df['Cluster'].value_counts().sort_index()
        
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        colors_bar = plt.cm.Set3(range(n_clusters))
        ax2.bar(cluster_counts.index + 1, cluster_counts.values, color=colors_bar, edgecolor='black')
        ax2.set_xlabel('Cluster', fontsize=11)
        ax2.set_ylabel('Number of Customers', fontsize=11)
        ax2.set_title('Customers per Cluster', fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        st.pyplot(fig2)
    
    # Main clustering visualization
    st.subheader("Customer Segments")
    
    fig3, ax3 = plt.subplots(figsize=(12, 7))
    colors = plt.cm.Set3(range(n_clusters))
    
    for i in range(n_clusters):
        cluster_data = X[y_pred == i]
        ax3.scatter(cluster_data[:, 0], cluster_data[:, 1], 
                   s=100, c=[colors[i]], label=f'Cluster {i+1}', alpha=0.6, edgecolors='black')
    
    # Plot centroids
    centroids = kmeans.cluster_centers_
    ax3.scatter(centroids[:, 0], centroids[:, 1], 
               s=400, c='yellow', marker='*', edgecolors='black', linewidths=2, label='Centroids')
    
    ax3.set_xlabel(feature_x, fontsize=12)
    ax3.set_ylabel(feature_y, fontsize=12)
    ax3.set_title('Customer Segments - K-Means Clustering', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=10, loc='best')
    ax3.grid(True, alpha=0.3)
    
    st.pyplot(fig3)

# Tab 3: Analysis
with tab3:
    st.header("Cluster Analysis")
    
    for i in range(n_clusters):
        with st.expander(f"📌 Cluster {i+1} - {len(df[df['Cluster'] == i])} Customers", expanded=True):
            cluster_data = df[df['Cluster'] == i]
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Customers", len(cluster_data))
            with col2:
                if 'Age' in df.columns:
                    st.metric("Avg Age", f"{cluster_data['Age'].mean():.1f}")
            with col3:
                if 'Annual Income (k$)' in df.columns:
                    st.metric("Avg Income", f"${cluster_data['Annual Income (k$)'].mean():.1f}k")
            with col4:
                if 'Spending Score (1-100)' in df.columns:
                    st.metric("Avg Spending", f"{cluster_data['Spending Score (1-100)'].mean():.1f}/100")
            
            if 'Gender' in df.columns:
                st.write("**Gender Distribution:**")
                gender_dist = cluster_data['Gender'].value_counts()
                col1, col2 = st.columns(2)
                with col1:
                    st.write(gender_dist.to_dict())
                with col2:
                    fig, ax = plt.subplots(figsize=(5, 3))
                    ax.pie(gender_dist.values, labels=gender_dist.index, autopct='%1.1f%%', startangle=90)
                    ax.set_title(f'Cluster {i+1} Gender Split')
                    st.pyplot(fig)

# Tab 4: Export
with tab4:
    st.header("Export Results")
    
    st.subheader("Download Clustered Data")
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download CSV with Clusters",
        data=csv,
        file_name='customers_with_clusters.csv',
        mime='text/csv',
    )
    
    st.subheader("Cluster Summary")
    summary_data = []
    for i in range(n_clusters):
        cluster_data = df[df['Cluster'] == i]
        summary_data.append({
            'Cluster': i + 1,
            'Count': len(cluster_data),
            'Avg Age': cluster_data['Age'].mean() if 'Age' in df.columns else 'N/A',
            'Avg Income': cluster_data['Annual Income (k$)'].mean() if 'Annual Income (k$)' in df.columns else 'N/A',
            'Avg Spending': cluster_data['Spending Score (1-100)'].mean() if 'Spending Score (1-100)' in df.columns else 'N/A'
        })
    
    summary_df = pd.DataFrame(summary_data)
    st.dataframe(summary_df, use_container_width=True)
    
    summary_csv = summary_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Cluster Summary",
        data=summary_csv,
        file_name='cluster_summary.csv',
        mime='text/csv',
    )

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Customer Clustering Dashboard | Built with Streamlit 🎈</p>
    </div>
""", unsafe_allow_html=True)
