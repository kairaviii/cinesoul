import random
from pathlib import Path
import pandas as pd
import requests
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

folder = Path(__file__).parent
st.set_page_config(page_title="Cinesoul", page_icon="🍿", layout="wide")

try:
    API_KEY = st.secrets["OMDB_KEY"]
except (KeyError, FileNotFoundError):
    API_KEY = ""

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
.stApp {background: linear-gradient(180deg, #7f0d14 0px, #14181c 420px) no-repeat, #14181c; color: #9ab;}
[data-testid="stHeader"] {background: transparent;}
.stApp p, .stApp label, .stApp input, .stApp button, .stApp h1, .stApp h2 {font-family: 'Inter', sans-serif;}
.stApp h1 {color: #fff; font-weight: 800; letter-spacing: -1px;}
[data-testid="stImage"] img {border-radius: 5px; border: 2px solid #345;}
[data-testid="stImage"] img:hover {border-color: #00e054;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    movies = pd.read_csv(folder / "movies.csv")
    links = pd.read_csv(folder / "links.csv")
    ratings = pd.read_csv(folder / "ratings.csv")
    movies = movies.merge(links, on="movieId", how="left")
    stats = ratings.groupby("movieId")["rating"].agg(["mean", "count"])
    movies = movies.join(stats, on="movieId").fillna({"mean": 0, "count": 0})
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float).fillna(0)
    # a few perfect ratings shouldn't beat hundreds of very good ones
    weight = movies["count"] / (movies["count"] + 50)
    movies["weighted"] = weight * movies["mean"] + (1 - weight) * ratings["rating"].mean()
    users = ratings.pivot(index="movieId", columns="userId", values="rating")
    users = users.reindex(movies["movieId"]).fillna(0).to_numpy()
    genres = CountVectorizer(tokenizer=lambda g: g.split("|"), token_pattern=None).fit_transform(movies["genres"])
    return movies, users, genres

@st.cache_data
def fetch_info(imdb_id, key):
    params = {"apikey": key, "i": f"tt{imdb_id:07d}"}
    data = requests.get("https://www.omdbapi.com/", params=params, timeout=10).json()
    if data.get("Response") != "True":
        raise ValueError(data.get("Error", "No result"))
    return data

def get_info(imdb_id):
    if not API_KEY or pd.isna(imdb_id):
        return {}
    try:
        return fetch_info(int(imdb_id), API_KEY)
    except (requests.RequestException, ValueError):
        return {}

movies, users, genres = load_data()

# remember selections while moving between pages
defaults = {"page": "Top rated", "genre": "All", "sort": "Best", "choice": 0,
            "n": 12, "min_year": 1900, "min_rating": 3.0, "min_count": 20}
for k, v in defaults.items():
    st.session_state[k] = st.session_state.get(k, v)

def open_movie(i):
    st.session_state.opened = i

def go_back():
    st.session_state.opened = None

def surprise():
    st.session_state.choice = random.choice(movies[movies["count"] >= 50].index.tolist())

# ---------- details page ----------
if st.session_state.get("opened") is not None:
    movie = movies.loc[st.session_state.opened]
    info = get_info(movie["imdbId"])
    st.button("← Back", on_click=go_back)
    left, right = st.columns([1, 3])
    if info.get("Poster", "N/A") != "N/A":
        left.image(info["Poster"])
    with right:
        st.title(movie["title"])
        st.write(movie["genres"].replace("|", " • "))
        st.write(f"⭐ {movie['mean']:.1f} / 5 ({int(movie['count'])} ratings)")
        for label, field in [
            ("Plot", "Plot"), ("Director", "Director"), ("Writer", "Writer"),
            ("Cast", "Actors"), ("Runtime", "Runtime"), ("Age rating", "Rated"),
            ("IMDb rating", "imdbRating"), ("Language", "Language"),
            ("Country", "Country"), ("Awards", "Awards"),
        ]:
            value = info.get(field, "N/A")
            if value != "N/A":
                st.markdown(f"**{label}:** {value}")
    st.stop()

# ---------- top bar ----------
st.title("🍿 CineSoul Picks")
all_genres = sorted(set("|".join(movies["genres"]).split("|")) - {"(no genres listed)"})
st.pills("Genre", ["All"] + all_genres, key="genre", label_visibility="collapsed")

nav, sort_col, filter_col = st.columns([3, 1, 1])
nav.segmented_control("Section", ["Top rated", "For you"], key="page", label_visibility="collapsed")
sort_col.selectbox("Sort", ["Best", "Newest", "Most rated", "A to Z"], key="sort", label_visibility="collapsed")
with filter_col.popover("⚙ Filters"):
    st.slider("Movies to show", 6, 24, step=6, key="n")
    st.slider("Released in or after", 1900, 2018, key="min_year")
    st.slider("Minimum average rating", 0.0, 4.5, step=0.5, key="min_rating")
    st.slider("Minimum number of ratings", 1, 100, key="min_count")

s = st.session_state

if s.page == "For you":
    title_of = movies["title"].to_dict()
    st.selectbox("Because you liked", movies.index, format_func=title_of.get, key="choice")
    st.button("🎲 Surprise me", on_click=surprise)
    score = (0.8 * cosine_similarity(users[[s.choice]], users)[0]
             + 0.2 * cosine_similarity(genres[s.choice], genres)[0])
    results = movies.assign(score=score).drop(s.choice)
    heading = "Recommended for you"
else:
    results = movies.assign(score=movies["weighted"])
    heading = "Top rated"

results = results[
    (results["year"] >= s.min_year)
    & (results["mean"] >= s.min_rating)
    & (results["count"] >= s.min_count)
]
genre = s.genre or "All"
if genre != "All":
    results = results[results["genres"].str.contains(genre, regex=False)]

# pick the best matches first, then apply the chosen order
results = results.nlargest(s.n, "score")
if s.sort == "Newest":
    results = results.sort_values("year", ascending=False)
elif s.sort == "Most rated":
    results = results.sort_values("count", ascending=False)
elif s.sort == "A to Z":
    results = results.sort_values("title")

st.subheader(heading)
if results.empty:
    st.warning("No movies match. Try loosening the filters.")

found = results.index.tolist()
for start in range(0, len(found), 6):
    for col, i in zip(st.columns(6), found[start:start + 6]):
        movie = movies.loc[i]
        info = get_info(movie["imdbId"])
        if info.get("Poster", "N/A") != "N/A":
            col.image(info["Poster"])
        col.caption(f"**{movie['title']}**  \n★ {movie['mean']:.1f}")
        col.button("View", key=f"view_{i}", on_click=open_movie, args=(i,))