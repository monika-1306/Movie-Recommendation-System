# Movie Recommendation System

## Project Overview

This project is a simple content-based movie recommendation system developed using Python.

The system takes the user's movie preferences as input and recommends movies based on the similarity between the user's preferences and the content of movies in the dataset.

## Features

- Accepts user movie preferences
- Uses content-based filtering
- Uses TF-IDF vectorization
- Uses cosine similarity to calculate similarity
- Recommends the top 5 movies
- Displays a match score for each recommendation
- Evaluates recommendation quality using a preference match rate
- Supports multiple movie genres and keywords
- Runs through the console

## Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Cosine Similarity

## Dataset

The project uses a custom movie dataset containing:

- Movie title
- Genres
- Keywords

The dataset is stored in `movies.csv`.

## How It Works

1. The application loads the movie dataset.
2. Movie genres and keywords are combined into a single content field.
3. TF-IDF converts the movie content into numerical vectors.
4. The user enters their preferred movie characteristics.
5. The user's preference is converted into a TF-IDF vector.
6. Cosine similarity is calculated between the user preference and every movie.
7. Movies are ranked according to their similarity scores.
8. The top 5 movies are displayed.
9. The system calculates a preference match rate to provide a simple evaluation of recommendation quality.

## Recommendation Algorithm

### TF-IDF

TF-IDF (Term Frequency-Inverse Document Frequency) is used to represent movie content numerically based on the importance of words.

### Cosine Similarity

Cosine similarity is used to measure how similar the user's preference is to each movie's content.

Higher similarity means the movie is more closely related to the user's preference.

## Installation

Create a virtual environment:

```bash
python -m venv venv