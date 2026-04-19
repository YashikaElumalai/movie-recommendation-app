import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("🎬 Movie Recommendation App")

# Load dataset
df = pd.read_csv("movies.csv")

# Convert genre to vectors
vectorizer = TfidfVectorizer()
vectors = vectorizer.fit_transform(df["genre"])

# similarity matrix
similarity = cosine_similarity(vectors)

movie = st.selectbox("Select a Movie", df["title"])

if st.button("Recommend"):
    idx = df[df["title"] == movie].index[0]
    
    scores = list(enumerate(similarity[idx]))
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)

    st.subheader("Recommended Movies:")

    for i in sorted_scores[1:5]:
        st.write("🍿", df.iloc[i[0]]["title"])
