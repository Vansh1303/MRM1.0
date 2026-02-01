# app.py

from flask import Flask, jsonify, request
import pandas as pd
from recomm import get_top_n_recommendations, user_item_matrix, user_similarity, movie_similarity

# Initialize Flask app
app = Flask(__name__)

# Recommendation endpoint
@app.route('/recommend', methods=['GET'])
def recommend():
    # Check and get the user ID
    user_id = request.args.get('user_id')
    if user_id is None:
        return jsonify({"error": "user_id is required"}), 400
    
    try:
        user_id = int(user_id)
    except ValueError:
        return jsonify({"error": "Invalid user_id format"}), 400

    # Get recommendations
    recommendations = get_top_n_recommendations(user_id, user_item_matrix, user_similarity, movie_similarity, n=10)

    # Return response
    if not recommendations:
        return jsonify({"error": "No recommendations available for this user."}), 404
    
    return jsonify(recommendations)

if __name__ == '__main__':
    app.run(debug=True)

    




