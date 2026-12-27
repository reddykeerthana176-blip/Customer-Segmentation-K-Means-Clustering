
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("🛍️ Customer Segmentation Dashboard")
st.markdown("### K-Means Clustering Based Customer Analysis")

# Load dataset
data = pd.read_csv("Mall_Customers.csv")

st.sidebar.title("Dashboard Menu")
st.sidebar.success("Dataset Loaded Successfully")

# Select features
X = data.iloc[:, [3, 4]]

# Apply KMeans
kmeans = KMeans(
    n_clusters=5,
    init="k-means++",
    random_state=0,
    n_init=10
)

data["Cluster"] = kmeans.fit_predict(X)

# Overview metrics
st.subheader("📌 Dashboard Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Customers", len(data))

with col2:
    st.metric("Customer Clusters", 5)

with col3:
    st.metric("Average Annual Income",
              f"${data['Annual Income (k$)'].mean():.2f}k")

st.divider()

# Customer segmentation chart
st.subheader("🎯 Customer Segmentation")

fig = px.scatter(
    data,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    color="Cluster",
    hover_data=["CustomerID", "Gender", "Age"],
    title="Customer Groups using K-Means"
)

st.plotly_chart(fig, use_container_width=True)

# Cluster analysis
st.subheader("📊 Cluster Analysis")

cluster_count = data["Cluster"].value_counts().sort_index()

fig2 = px.bar(
    x=["Cluster " + str(i+1) for i in cluster_count.index],
    y=cluster_count.values,
    labels={"x": "Customer Cluster", "y": "Number of Customers"},
    title="Customers in Each Cluster"
)

st.plotly_chart(fig2, use_container_width=True)

# Customer data
st.subheader("👥 Customer Details")

st.dataframe(data, use_container_width=True)

# Prediction section
st.subheader("🔮 Predict Customer Segment")

income = st.number_input(
    "Annual Income (k$)",
    min_value=0.0,
    max_value=200.0,
    value=50.0
)

score = st.slider(
    "Spending Score",
    min_value=1,
    max_value=100,
    value=50
)

if st.button("Predict Customer Cluster"):
    prediction = kmeans.predict([[income, score]])
    st.success(f"Customer belongs to Cluster {prediction[0] + 1}")

st.caption("Developed using Python, Streamlit, Plotly and K-Means Clustering")
