import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Load movie dataset
movies = pd.read_csv("movies.csv")

# Combine genres and keywords
movies["content"] = movies["genres"] + " " + movies["keywords"]

# Convert movie content into TF-IDF vectors
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(movies["content"])

# Calculate similarity between movies
similarity_matrix = cosine_similarity(tfidf_matrix)


def recommend_movies(preference, number_of_recommendations=5):

    # Convert user preference into TF-IDF vector
    preference_vector = vectorizer.transform([preference])

    # Calculate similarity between user preference and every movie
    scores = cosine_similarity(preference_vector, tfidf_matrix)[0]

    # Get indexes of highest similarity scores
    recommended_indexes = scores.argsort()[::-1][:number_of_recommendations]

    print("\nRecommended Movies:")
    print("----------------------------------------")

    # Display recommendations
    for rank, index in enumerate(recommended_indexes, start=1):

        movie_name = movies.iloc[index]["title"]
        score = scores[index] * 100

        print(f"{rank}. {movie_name} - Match Score: {score:.2f}%")

    # Evaluate recommendation quality
    preference_words = set(preference.lower().split())

    matched_movies = 0

    for index in recommended_indexes:

        movie_content = movies.iloc[index]["content"].lower()

        if any(word in movie_content for word in preference_words):
            matched_movies += 1

    match_rate = (matched_movies / number_of_recommendations) * 100

    print("\nRecommendation Quality:")
    print("----------------------------------------")
    print(f"Recommended Movies: {number_of_recommendations}")
    print(f"Preference-Matched Movies: {matched_movies}")
    print(f"Preference Match Rate: {match_rate:.2f}%")


print("========================================")
print("       MOVIE RECOMMENDATION SYSTEM")
print("========================================")

print("\nExample preferences:")
print("action superhero")
print("romance love")
print("science fiction space")
print("horror thriller")

preference = input("\nEnter your movie preference: ")

if preference.strip():
    recommend_movies(preference)
else:
    print("Please enter a preference.")