import praw
import pandas as pd
from datetime import datetime
import time
import re

# --- Reddit API Configuration ---
# IMPORTANT: Use the same credentials as your app.py
reddit = praw.Reddit(
    client_id="yF_jugKbJTOxhOVzYHBSww",  # Replace this
    client_secret="reYtubwMh14ZhdG3-pi5_j0OcN2lIA", # Replace this
    user_agent="script:rinahs:v0.1 (by /u/Rich_Ad3020)" # Replace this
)

# --- Configuration ---
# List of subreddits to scan for users with personality flairs
TARGET_SUBREDDITS = ['mbti', 'infj', 'entp', 'intj', 'enfp', 'istj', 'isfj']
# Number of posts to check in each subreddit
POST_LIMIT_PER_SUBREDDIT = 200
# Output file name
OUTPUT_CSV_FILE = 'behavioral_dataset.csv'

# --- MBTI to Type A/B Mapping ---
# Heuristic: Types with Thinking (T) and Judging (J) are considered Type A
TYPE_A_MBTI = ['INTJ', 'ENTJ', 'ISTJ', 'ESTJ']
ALL_MBTI_TYPES = [
    'INTJ', 'INTP', 'ENTJ', 'ENTP', 'INFJ', 'INFP', 'ENFJ', 'ENFP',
    'ISTJ', 'ISFJ', 'ESTJ', 'ESFJ', 'ISTP', 'ISFP', 'ESTP', 'ESFP'
]

def get_personality_from_flair(flair_text):
    """Checks if a flair contains a valid MBTI type and maps it to Type A/B."""
    if not flair_text:
        return None
    
    # Use regex to find a potential MBTI type in the flair
    match = re.search(r'\b([IE][NS][TF][JP])\b', flair_text.upper())
    if match:
        mbti_type = match.group(1)
        if mbti_type in ALL_MBTI_TYPES:
            if mbti_type in TYPE_A_MBTI:
                return 'A'
            else:
                return 'B'
    return None

def calculate_behavioral_features(redditor):
    """Fetches user activity and calculates behavioral metrics."""
    try:
        # Fetch a sample of recent activity
        comments = list(redditor.comments.new(limit=100))
        submissions = list(redditor.submissions.new(limit=50))
        
        num_comments = len(comments)
        num_submissions = len(submissions)
        total_activity = num_comments + num_submissions

        if total_activity == 0:
            return None # Skip users with no recent activity

        # Calculate metrics
        account_age_days = (datetime.utcnow() - datetime.utcfromtimestamp(redditor.created_utc)).days
        activity_rate = total_activity / account_age_days if account_age_days > 0 else total_activity
        post_ratio = num_submissions / total_activity if total_activity > 0 else 0
        
        comment_lengths = [len(c.body) for c in comments]
        submission_lengths = [len(s.title) + len(s.selftext) for s in submissions]
        avg_length = sum(comment_lengths + submission_lengths) / total_activity if total_activity > 0 else 0
        
        comment_subreddits = {c.subreddit.display_name for c in comments}
        submission_subreddits = {s.subreddit.display_name for s in submissions}
        subreddit_diversity = len(comment_subreddits.union(submission_subreddits))

        return [activity_rate, post_ratio, avg_length, subreddit_diversity]

    except Exception as e:
        print(f"  - Could not process user {redditor.name}: {e}")
        return None

# --- Main Scraping Logic ---
def main():
    print("Starting data collection for behavioral analysis...")
    collected_data = []
    processed_users = set()

    for subreddit_name in TARGET_SUBREDDITS:
        print(f"\nScanning subreddit: r/{subreddit_name}")
        try:
            subreddit = reddit.subreddit(subreddit_name)
            # Check the 'hot' posts in the subreddit
            for post in subreddit.hot(limit=POST_LIMIT_PER_SUBREDDIT):
                author = post.author
                if author and author.name not in processed_users:
                    processed_users.add(author.name) # Ensure we only process each user once
                    
                    # Get personality type from user's flair in this subreddit
                    personality_type = get_personality_from_flair(post.author_flair_text)
                    
                    if personality_type:
                        print(f"  - Found user: u/{author.name} with flair '{post.author_flair_text}' -> Mapped to Type {personality_type}")
                        
                        # Calculate behavioral features
                        features = calculate_behavioral_features(author)
                        
                        if features:
                            # Add data to our list
                            row = [author.name, personality_type] + features
                            collected_data.append(row)
                            print(f"    - Successfully collected data. Total users found: {len(collected_data)}")
                    
                    # Respect Reddit's API rate limits
                    time.sleep(1)

        except Exception as e:
            print(f"Could not access subreddit r/{subreddit_name}: {e}")

    # --- Save Data to CSV ---
    if collected_data:
        columns = ['username', 'personality_type', 'activity_rate', 'post_ratio', 'avg_length', 'subreddit_diversity']
        df = pd.DataFrame(collected_data, columns=columns)
        df.to_csv(OUTPUT_CSV_FILE, index=False)
        print(f"\nData collection complete! Saved {len(df)} users to '{OUTPUT_CSV_FILE}'.")
    else:
        print("\nData collection finished, but no users were found. Try adding more subreddits or increasing the post limit.")

if __name__ == '__main__':
    main()
