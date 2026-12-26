# CineSoul

Can't decide what to watch? CineSoul finds your next film.

## What you can do
- Get recommendations based on a movie you love
- Browse top-rated films
- Filter by genre, release year, rating and number of ratings
- Sort by best match, newest, most rated or A to Z
- Discover a random starting film with **Surprise me**
- Open any movie to see its poster, plot, director, cast, awards and more

## How it works
Recommendations are 80% rating patterns (films rated similarly by the same people) and 20% genre similarity, both measured with cosine similarity.

## Run it yourself
1. `pip install -r requirements.txt`
2. Add `OMDB_KEY = "your-key"` to `.streamlit/secrets.toml`
3. `python -m streamlit run app.py`

## Data
Movie data from MovieLens (GroupLens), covering films up to 2018. Posters and details from OMDb.
