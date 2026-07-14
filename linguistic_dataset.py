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
TARGET_SUBREDDITS = ['mbti', 'infj', 'entp', 'intj', 'enfp', 'istj', 'isfj', 'estp', 'infp']
POST_LIMIT_PER_SUBREDDIT = 250 # Increased limit to find more users
OUTPUT_CSV_FILE = 'linguistic_dataset.csv'
MIN_TEXT_LENGTH = 500 # Minimum total characters a user must have to be included

# --- MBTI to Type A/B Mapping ---
TYPE_A_MBTI = ['INTJ', 'ENTJ', 'ISTJ', 'ESTJ']
ALL_MBTI_TYPES = [
    'INTJ', 'INTP', 'ENTJ', 'ENTP', 'INFJ', 'INFP', 'ENFJ', 'ENFP',
    'ISTJ', 'ISFJ', 'ESTJ', 'ESFJ', 'ISTP', 'ISFP', 'ESTP', 'ESFP'
]

def get_personality_from_flair(flair_text):
    """Checks if a flair contains a valid MBTI type and maps it to Type A/B."""
    if not flair_text:
        return None
    match = re.search(r'\b([IE][NS][TF][JP])\b', flair_text.upper())
    if match:
        mbti_type = match.group(1)
        if mbti_type in ALL_MBTI_TYPES:
            return 'A' if mbti_type in TYPE_A_MBTI else 'B'
    return None

def fetch_user_text(redditor):
    """Fetches and aggregates all text from a user's recent activity."""
    try:
        comments = list(redditor.comments.new(limit=50))
        
        # Aggregate all text content
        user_text = " ".join([c.body for c in comments])
        
        # --- THIS IS THE FIX ---
        # Replace newline characters with a space to prevent breaking the CSV format
        user_text = user_text.replace('\n', ' ').replace('\r', ' ')
        
        # Return text only if it meets the minimum length requirement
        if len(user_text.strip()) >= MIN_TEXT_LENGTH:
            return user_text
        else:
            print(f"    - Skipping user u/{redditor.name}, not enough text content.")
            return None
            
    except Exception as e:
        print(f"  - Could not process user {redditor.name}: {e}")
        return None

# --- Main Scraping Logic ---
def main():
    print("Starting LINGUISTIC data collection...")
    collected_data = []
    processed_users = set()

    for subreddit_name in TARGET_SUBREDDITS:
        print(f"\nScanning subreddit: r/{subreddit_name}")
        try:
            subreddit = reddit.subreddit(subreddit_name)
            for post in subreddit.hot(limit=POST_LIMIT_PER_SUBREDDIT):
                author = post.author
                if author and author.name not in processed_users:
                    processed_users.add(author.name)
                    
                    personality_type = get_personality_from_flair(post.author_flair_text)
                    
                    if personality_type:
                        print(f"  - Found user: u/{author.name} with flair '{post.author_flair_text}' -> Mapped to Type {personality_type}")
                        
                        # Fetch the user's text content
                        text_content = fetch_user_text(author)
                        
                        if text_content:
                            # Add data to our list
                            collected_data.append({'text': text_content, 'personality_type': personality_type})
                            print(f"    - Successfully collected text. Total users found: {len(collected_data)}")
                    
                    time.sleep(1) # Respect API rate limits

        except Exception as e:
            print(f"Could not access subreddit r/{subreddit_name}: {e}")

    # --- Save Data to CSV ---
    if collected_data:
        df = pd.DataFrame(collected_data)
        df.to_csv(OUTPUT_CSV_FILE, index=False)
        print(f"\nData collection complete! Saved text from {len(df)} users to '{OUTPUT_CSV_FILE}'.")
    else:
        print("\nData collection finished, but no users with sufficient text were found.")

if __name__ == '__main__':
    main()
