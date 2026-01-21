from flask import Flask, render_template, jsonify, request
import pandas as pd
import requests
import os
from dotenv import load_dotenv
load_dotenv()
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ============================
# INIT
# ============================

load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY")

app = Flask(__name__)

# ============================
# MOVIE DATA
# ============================

movies_data = [
    ("Interstellar", "Sci-Fi space future"),
    ("Inception", "Sci-Fi dream thriller"),
    ("Tenet", "Sci-Fi time action"),
    ("The Dark Knight", "Action crime hero"),
    ("Avengers", "Action superhero"),
    ("Gladiator", "Action war drama"),
    ("Joker", "Drama psychological"),
    ("Titanic", "Romance drama"),
    ("The Martian", "Sci-Fi space survival"),
    ("Arrival", "Sci-Fi alien communication")
]

df = pd.DataFrame(movies_data, columns=["title", "genre"])
df["combined"] = df["title"] + " " + df["genre"]

# ============================
# ML SETUP
# ============================

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
tfidf_matrix = vectorizer.fit_transform(df["combined"])

user_ratings = {}

# ============================
# POSTER FETCHER
# ============================

def get_poster(title):
    if not TMDB_API_KEY:
        return "https://via.placeholder.com/300x450?text=No+API+Key"

    try:
        url = "https://api.themoviedb.org/3/search/movie"
        params = {
            "api_key": TMDB_API_KEY,
            "query": title
        }

        res = requests.get(url, params=params, timeout=5).json()

        if res.get("results"):
            poster = res["results"][0].get("poster_path")
            if poster:
                return f"https://image.tmdb.org/t/p/w500{poster}"

    except Exception as e:
        print("Poster error:", e)

    return "https://via.placeholder.com/300x450?text=No+Poster"


# ============================
# ROUTES
# ============================

@app.route("/")
def home():
    return "Backend running"

@app.route("/ui")
def ui():
    return render_template("main.html")

# ----------------------------
# LOAD MOVIES
# ----------------------------
@app.route("/movies")
def movies():
    genre = request.args.get("genre")
    query = request.args.get("search")

    filtered = df

    if genre:
        filtered = filtered[filtered["genre"].str.contains(genre, case=False)]

    if query:
        filtered = filtered[filtered["title"].str.contains(query, case=False)]

    sample = filtered.sample(min(6, len(filtered)))

    return jsonify([
        {
            "title": row["title"],
            "genre": row["genre"],
            "poster": get_poster(row["title"])
        }
        for _, row in sample.iterrows()
    ])

# ----------------------------
# SEARCH
# ----------------------------
@app.route("/search")
def search():
    query = request.args.get("q", "").lower()

    if not query:
        return jsonify([])

    results = df[df["title"].str.lower().str.contains(query)]

    return jsonify([
        {
            "title": row["title"],
            "genre": row["genre"],
            "poster": get_poster(row["title"])
        }
        for _, row in results.head(6).iterrows()
    ])

# ----------------------------
# RATE MOVIE
# ----------------------------
@app.route("/rate", methods=["POST"])
def rate_movie():
    data = request.json
    user_ratings[data["title"]] = int(data["rating"])
    return jsonify({"message": "Rating saved"})

# ----------------------------
# RECOMMEND
# ----------------------------
@app.route("/recommend")
def recommend():
    title = request.args.get("title")

    if title not in df["title"].values:
        return jsonify([])

    idx = df[df["title"] == title].index[0]
    similarity = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()

    ranked = sorted(enumerate(similarity), key=lambda x: x[1], reverse=True)

    recommendations = []
    seen = set()

    for i, score in ranked:
        movie = df.iloc[i]["title"]

        if movie == title or movie in seen:
            continue

        boost = user_ratings.get(movie, 0) * 0.25

        recommendations.append({
            "title": movie,
            "genre": df.iloc[i]["genre"],
            "score": round(score + boost, 3),
            "poster": get_poster(movie)
        })

        seen.add(movie)

        if len(recommendations) == 6:
            break

    return jsonify(recommendations)

# ============================
# RUN
# ============================
if __name__ == "__main__":
    app.run(debug=True)
