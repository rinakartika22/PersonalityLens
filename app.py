from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import praw
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os
from datetime import datetime

# --- Initialize Flask App ---
app = Flask(__name__)
CORS(app)

# --- Load Trained Model and Vectorizer ---
try:
    with open('svm_personality_model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    with open('tfidf_vectorizer.pkl', 'rb') as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)
    print("Model and vectorizer loaded successfully.")
except FileNotFoundError:
    print("Error: Model or vectorizer files not found. Please run train_model.py first.")
    exit()

# --- Text Preprocessing Function ---
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    words = text.split()
    lemmatized_words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return ' '.join(lemmatized_words)

# --- Reddit API Configuration ---
reddit = praw.Reddit(
    client_id="yF_jugKbJTOxhOVzYHBSww",  # Replace this
    client_secret="reYtubwMh14ZhdG3-pi5_j0OcN2lIA", # Replace this
    user_agent="script:rinahs:v0.1 (by /u/Rich_Ad3020)" # Replace this
)
# --- API Endpoint Definition ---
@app.route('/analyze', methods=['POST'])
def analyze_personality():
    data = request.get_json()
    username = data.get('username')

    if not username:
        return jsonify({'error': 'Username is required'}), 400

    print(f"Received request to analyze user: {username}")

    try:
        redditor = reddit.redditor(username)
        _ = redditor.id
        
        print(f"Fetching posts and comments for u/{username}...")
        comments = list(redditor.comments.new(limit=100))
        submissions = list(redditor.submissions.new(limit=50))
        
        if not comments and not submissions:
             return jsonify({'error': f'User "{username}" has no public posts or comments.'}), 404
        
        # --- 1. LINGUISTIC ANALYSIS ---
        linguistic_text = " ".join([c.body for c in comments]) + " ".join([s.title + " " + s.selftext for s in submissions])
        processed_text = preprocess_text(linguistic_text)
        vectorized_text = vectorizer.transform([processed_text])
        linguistic_prediction = model.predict(vectorized_text)[0]
        probabilities = model.predict_proba(vectorized_text)[0]
        confidence = max(probabilities) * 100

        # --- 2. BEHAVIORAL ANALYSIS ---
        behavioral_insights = analyze_behavior(redditor, comments, submissions)

        # --- 3. (NEW) CREATE RAW DATA SAMPLE ---
        raw_data_sample = create_data_sample(comments, submissions)

        # --- 4. COMBINE RESULTS ---
        response = {
            'username': username,
            'linguistic_prediction': f'Type {linguistic_prediction}',
            'confidence': f'{confidence:.2f}%',
            'behavioral_insights': behavioral_insights,
            'raw_data_sample': raw_data_sample # Add sample to response
        }
        return jsonify(response)

    except Exception as e:
        print(f"An error occurred: {e}")
        if "404" in str(e):
             return jsonify({'error': f'Reddit user "{username}" not found.'}), 404
        return jsonify({'error': 'An internal error occurred during analysis.'}), 500

def create_data_sample(comments, submissions):
    """Creates a sample list of raw text data for display."""
    sample = []
    # Get up to 3 recent comments
    for c in comments[:3]:
        sample.append({
            "type": "Comment",
            "subreddit": f"r/{c.subreddit.display_name}",
            "content": c.body[:200] + '...' if len(c.body) > 200 else c.body
        })
    # Get up to 2 recent posts
    for s in submissions[:2]:
        sample.append({
            "type": "Post",
            "subreddit": f"r/{s.subreddit.display_name}",
            "content": s.title
        })
    return sample

def analyze_behavior(redditor, comments, submissions):
    """Calculates behavioral metrics from user activity."""
    num_comments = len(comments)
    num_submissions = len(submissions)
    total_activity = num_comments + num_submissions
    
    account_age_days = (datetime.utcnow() - datetime.utcfromtimestamp(redditor.created_utc)).days
    activity_rate = total_activity / account_age_days if account_age_days > 0 else total_activity
    post_ratio = num_submissions / total_activity if total_activity > 0 else 0
    
    comment_lengths = [len(c.body) for c in comments]
    submission_lengths = [len(s.title) + len(s.selftext) for s in submissions]
    avg_length = sum(comment_lengths + submission_lengths) / total_activity if total_activity > 0 else 0
    
    comment_subreddits = {c.subreddit.display_name for c in comments}
    submission_subreddits = {s.subreddit.display_name for s in submissions}
    subreddit_diversity = len(comment_subreddits.union(submission_subreddits))

    behavioral_tendency = ""
    if activity_rate > 1.5 and avg_length > 150 and post_ratio > 0.3:
        behavioral_tendency = "Suggests a tendency towards Type A behavior (high engagement, detailed posts)."
    elif subreddit_diversity > 20 and post_ratio < 0.1:
        behavioral_tendency = "Suggests a tendency towards Type B behavior (diverse interests, more responsive)."
    else:
        behavioral_tendency = "Behavior is balanced and does not strongly indicate a specific type."

    return {
        "activity_rate": f"{activity_rate:.2f} activities/day",
        "comment_to_post_ratio": f"{num_comments} comments to {num_submissions} posts",
        "average_content_length": f"{avg_length:.0f} characters",
        "subreddit_diversity": f"{subreddit_diversity} unique subreddits",
        "heuristic_summary": behavioral_tendency
    }

# --- Run the Flask App ---
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
