🎬 CineStream – Movie Recommendation System
CineStream is a content-based movie recommendation system built using Python, Flask, and Machine Learning.
It recommends movies based on similarity using TF-IDF + Cosine Similarity, with real movie posters fetched from the TMDB API.
🚀 Features
🎯 Content-based movie recommendations
🔍 Search movies by title
🎭 Filter movies by genre
⭐ Rate movies to improve recommendations
🧠 ML-based similarity using TF-IDF
🖼️ Real movie posters using TMDB API
⚡ Fast loading with poster caching
🎨 Clean UI built with Tailwind CSS
🛠 Tech Stack
Backend
Python
Flask
Pandas
Scikit-Learn
Requests
Dotenv
Frontend
HTML
Tailwind CSS
JavaScript
Machine Learning
TF-IDF Vectorization
Cosine Similarity
API
TMDB (The Movie Database)
📁 Project Structure
Copy code

cinestream/
│
├── app.py                # Flask backend
├── templates/
│   └── main.html         # Frontend UI
├── .env                  # TMDB API key
├── requirements.txt
├── README.md
└── __pycache__/
🔑 Environment Setup
1️⃣ Install Dependencies
Copy code
Bash
pip install flask pandas scikit-learn requests python-dotenv
2️⃣ Create .env File
Copy code
Env
TMDB_API_KEY=your_api_key_here
Get API key from: https://www.themoviedb.org/
▶️ Run the Project
Copy code
Bash
python app.py
Then open:
Copy code

http://127.0.0.1:5000/ui
🧠 How Recommendation Works
Movies are converted into text using:
Copy code

title + genre
TF-IDF vectorization is applied
Cosine similarity finds similar movies
User ratings boost recommendations
TMDB API fetches posters dynamically
📸 Preview
✔ Movie cards with posters
✔ Genre filtering
✔ Search functionality
✔ Recommendation button
✔ Rating system
📌 Future Improvements
User authentication
Database storage (MongoDB / PostgreSQL)
Collaborative filtering
Deploy on Render / Railway
Pagination & lazy loading
