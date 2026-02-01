# recomm.py

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Load data
print("Loading data...")
movies = pd.read_csv(r'c:\Users\Vansh\Documents\MovieRecomm\ml-latest-small\ml-latest-small\movies.csv')
ratings = pd.read_csv(r'C:\Users\Vansh\Documents\MovieRecomm\ml-latest-small\ml-latest-small\ratings.csv')

# Check for missing values
print("Checking for missing values...")
print(movies.isnull().sum())
print(ratings.isnull().sum())

# Remove users with fewer than 5 ratings
ratings_filtered = ratings[ratings.groupby('userId')['rating'].transform('count') >= 5]

# Normalize ratings
user_means = ratings_filtered.groupby('userId')['rating'].mean()
ratings_filtered['normalized_rating'] = ratings_filtered['rating'] - ratings_filtered['userId'].map(user_means)

# Prepare movie features
movies['genres'] = movies['genres'].apply(lambda x: x.split('|'))
mlb = MultiLabelBinarizer()
movie_features = mlb.fit_transform(movies['genres'])
movie_features_df = pd.DataFrame(movie_features, columns=mlb.classes_, index=movies['movieId'])

# Compute movie similarity
movie_similarity = cosine_similarity(movie_features_df)

# Create user-item matrix
user_item_matrix = ratings_filtered.pivot_table(index='userId', columns='movieId', values='normalized_rating').fillna(0)

# Compute user similarity
user_similarity = cosine_similarity(user_item_matrix)

# Define hybrid recommendation function
def hybrid_recommendation(user_id, movie_id, user_item_matrix, user_similarity, movie_similarity):
    if movie_id in user_item_matrix.columns and user_id in user_item_matrix.index:
        user_index = user_item_matrix.index.get_loc(user_id)
        similar_users = user_similarity[user_index]
        user_ratings = user_item_matrix.fillna(0).values

        # Collaborative Filtering prediction
        if movie_id in user_item_matrix.columns:
            movie_index = user_item_matrix.columns.get_loc(movie_id)
            cf_prediction = similar_users.dot(user_ratings[:, movie_index]) / (sum(similar_users) or 1)

        else:
            cf_prediction = user_item_matrix.mean().mean()

        # Content-Based Filtering prediction
        movie_index = movie_features_df.index.get_loc(movie_id)
        movie_sim = movie_similarity[movie_index]
        watched_movies = user_item_matrix.loc[user_id].dropna().index

        if len(watched_movies) > 0:
            watched_movie_indexes = [movie_features_df.index.get_loc(m) for m in watched_movies]
            cb_prediction = movie_sim[watched_movie_indexes].mean()
        else:
            cb_prediction = movie_similarity.mean().mean()

        # Weighted hybrid prediction
        hybrid_prediction = (0.2 * cf_prediction) + (0.8 * cb_prediction)
        return hybrid_prediction
    else:
        return user_item_matrix.mean().mean()

# Train-test split
train_data, test_data = train_test_split(ratings_filtered, test_size=0.2, random_state=42)

# Evaluation function
def evaluate_model(test_data, user_item_matrix, user_similarity, movie_similarity):
    actual_ratings = []
    predicted_ratings = []
    for _, row in test_data.iterrows():
        user_id = row['userId']
        movie_id = row['movieId']
        actual_rating = row['rating']
        predicted_rating = hybrid_recommendation(user_id, movie_id, user_item_matrix, user_similarity, movie_similarity)
        actual_ratings.append(actual_rating)
        predicted_ratings.append(predicted_rating)
    rmse = np.sqrt(mean_squared_error(actual_ratings, predicted_ratings))
    return rmse

# Calculate RMSE for the test set
rmse_score = evaluate_model(test_data, user_item_matrix, user_similarity, movie_similarity)
print(f"Hybrid Model RMSE: {rmse_score}")

# Function to get top N recommendations for a user
def get_top_n_recommendations(user_id, user_item_matrix, user_similarity, movie_similarity, n=10):
    if user_id not in user_item_matrix.index:
        return []
    predicted_ratings = []
    all_movie_ids = user_item_matrix.columns

    for movie_id in all_movie_ids:
        predicted_rating = hybrid_recommendation(user_id, movie_id, user_item_matrix, user_similarity, movie_similarity)
        predicted_ratings.append((movie_id, predicted_rating))

    # Sort and select top N recommendations
    top_n_movies = sorted(predicted_ratings, key=lambda x: x[1], reverse=True)[:n]
    return top_n_movies

