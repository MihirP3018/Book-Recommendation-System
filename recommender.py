import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from streamlit import user

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'models' / 'final_model.pkl'

# Load saved model
def load_model():
    model = joblib.load(MODEL_PATH)
    if model['model_name'] != 'Content-Based':
        raise ValueError('Unsupported recommendation model.')

    return model

# Display recommended book information
def display_books(model, isbns):
    books = model["model_books"]
    columns = [
        "ISBN", "Book-Title", "Book-Author", "Publisher",
        "Year-Of-Publication", "Image-URL-M", "Image-URL-L"
    ]

    recommendations = (
        books.set_index("ISBN")
        .reindex(isbns)
        .reset_index()
    )

    return recommendations[columns]

# Popularity-based recommendation
def popularity_recommend(model, user_id = None, n = 10):
    popular_books = model['popular_books']
    user_history = model['user_history']
    seen = user_history.get(user_id, set())
    recommendations = popular_books[~popular_books['ISBN'].isin(seen)]

    return recommendations['ISBN'].head(n).tolist()

# Similar-book recommendation
def similar_books(model, book_title, n = 10):
    books = model['model_books']
    tfidf_matrix = model['tfidf_matrix']
    matches = books[books['Book-Title'].str.lower() == book_title.lower()]
    if matches.empty:
        return display_books(model, [])

    isbn = matches['ISBN'].iloc[0]
    index = model['isbn_index'][isbn]
    similarity = cosine_similarity(
        tfidf_matrix[index], 
        tfidf_matrix
    ).flatten()

    ranked_books = books.iloc[np.argsort(similarity)[::-1]]

    recommendations = ranked_books[
        ranked_books['Book-Title'].str.lower()
        != book_title.lower()
    ]

    recommendations = recommendations.drop_duplicates(
        subset = 'Book-Title'
    )

    isbns = recommendations['ISBN'].head(n).tolist()

    return display_books(model, isbns)

# Personalized content-based recommendation
def content_recommend(model, user_id, n = 10):
    books = model['model_books']
    tfidf_matrix = model['tfidf_matrix']
    favorite_books = model['favorite_books']
    isbn_index = model['isbn_index']
    user_history = model['user_history']

    if user_id not in favorite_books:
        return popularity_recommend(model, user_id, n)

    isbn = favorite_books[user_id]
    index = isbn_index[isbn]
    similarity = cosine_similarity(
        tfidf_matrix[index],
        tfidf_matrix
    ).flatten()

    seen = user_history.get(user_id, set())
    ranked_books = books.iloc[
        np.argsort(similarity)[::-1]
    ]

    recommendations = ranked_books[
        ~ranked_books['ISBN'].isin(seen)
    ]

    recommendations = recommendations.drop_duplicates(
        subset = 'Book-Title'
    )

    return recommendations['ISBN'].head(n).tolist()

# Final recommendation function
def final_recommendation(model, user_id = None, n = 10):
    recommendations = content_recommend(model, user_id, n)

    if len(recommendations) < n:
        popular = popularity_recommend(model, user_id, n)
        for isbn in popular:
            if isbn not in recommendations:
                recommendations.append(isbn)

            if len(recommendations) == n:
                break

    return display_books(model, recommendations[:n])

# Get popular book details
def get_popular_books(model, n = 10):
    isbns = popularity_recommend(model, n = n)
    return display_books(model, isbns)

# Get user's favorite book
def get_favorite_book(model, user_id):
    isbn = model['favorite_books'].get(user_id)
    if isbn is None:
        return None
    
    book = model['model_books']
    result = book[book['ISBN'] == isbn]

    if result.empty:
        return None

    return result.iloc[0]['Book-Title']