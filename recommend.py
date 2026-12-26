import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("movies.csv")

vectors = CountVectorizer(tokenizer=lambda g: g.split("|"), token_pattern=None).fit_transform(movies["genres"])

def recommend(title, n=5):
    matches = movies[movies["title"].str.contains(title, case=False, regex=False)]
    if matches.empty:
        return "Movie not found"
    i = matches.index[0]
    scores = pd.Series(cosine_similarity(vectors[i], vectors)[0])
    best = scores.drop(i).nlargest(n).index
    return movies.loc[best, "title"].tolist()

print(recommend(input("Enter a movie you like: ")))