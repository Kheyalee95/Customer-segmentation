import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from kneed import KneeLocator
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import LabelEncoder  

#page setup
st.set_page_config(page_icon="👥",page_title="Customer Segmentation",layout="wide")

#load the data
file = st.file_uploader(" ",type=["csv"])
df = None
if file:
    df = pd.read_csv(file)

with st.sidebar:
    st.title("Customer Segmentation")
    st.image("logo.png")
    if df is not None:
        features=st.multiselect("Select Features: ",options=df.columns,
                                default=["Annual Income (k$)","Spending Score (1-100)"]) 
        # If you want to only work with one dataset, you can set some default features(columns). Otherwise, do not give. If you 
        # upload any other dataset, then it will throw error since it will not have the default columns. 
        
        df = df.loc[:,features] # storing all the data in df
        
def preprocessing(df):
    #encoding
    encoder=LabelEncoder()
    for col in df.columns:
        if df[col].dtype==object:
            df[col]=encoder.fit_transform(df[col])
            
def elbow(): # to find the optimum number of clusters
    out = [] 
    k_values = range(1,11) # K-values are generally found within the range of 1-10
    for i in k_values:
        model=KMeans(n_clusters=i) # iterating though the K values
        model.fit(df) # training the model for each K value, when k is 1, then 2, then 3..
        out.append(model.inertia_) # finds the average distance of the datapoints from the clusters for each k value 
    KL = KneeLocator(k_values,out,curve="convex",direction = "decreasing") # creates the elbow method to find the optimum k value
    df1 = pd.DataFrame({"K_val":k_values,"inertia":out})
    st.subheader("Elbow Curve")
    st.line_chart(data=df1,x="K_val",y="inertia")
    return KL.elbow # elbow attribute finds the optimum K value

if df is not None:
    st.subheader("Sample data")
    st.write(df.sample(10))
    preprocessing(df)
    #optimized K value
    K = elbow()
    #model training
    model = KMeans(n_clusters=K) # passing the optimum number of clusters found in the elbow function
    model.fit(df)
    model
    labels = model.labels_ 
    labels
    df["clusters"]=labels
    #visualisation 
    st.subheader("Clustered Data")
    st.scatter_chart(data=df,x="Annual Income (k$)",y="Spending Score (1-100)",color="clusters")




