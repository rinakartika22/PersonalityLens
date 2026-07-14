import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import pickle

# --- 1. Data Loading and Preparation ---
print("Loading dataset...")
# Load the dataset (Note the updated filename 'essays.csv')
# The encoding='latin-1' is important for this specific file.
df = pd.read_csv('essays.csv', encoding='latin-1')

# The column names in this file start with a '#'
# We will rename them to remove it for easier access.
df = df.rename(columns={'#AUTHID': 'AUTHID', 'TEXT': 'TEXT', 'cEXT': 'cEXT', 'cNEU': 'cNEU', 'cAGR': 'cAGR', 'cCON': 'cCON', 'cOPN': 'cOPN'})


# Drop rows with missing text
df.dropna(subset=['TEXT'], inplace=True)

# --- CORRECTED LOGIC FOR TYPE A/B ---
# Rule: If Conscientiousness (cCON) is 'y' AND Neuroticism (cNEU) is 'y' -> Type A
# We no longer calculate a median.
print("Assigning personality types based on 'y'/'n' categories...")
df['TYPE'] = 'B' # Default to Type B
df.loc[(df['cCON'] == 'y') & (df['cNEU'] == 'y'), 'TYPE'] = 'A'


print(f"Dataset loaded. Found {len(df[df['TYPE'] == 'A'])} Type A samples and {len(df[df['TYPE'] == 'B'])} Type B samples.")

# --- 2. Text Preprocessing ---
print("Preprocessing text data...")
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    # Convert to lowercase
    text = text.lower()
    # Tokenize and lemmatize
    words = text.split()
    lemmatized_words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    return ' '.join(lemmatized_words)

# Apply the preprocessing to the TEXT column
df['processed_text'] = df['TEXT'].apply(preprocess_text)

# --- 3. Feature Extraction (TF-IDF) ---
print("Extracting features using TF-IDF...")
# We use a TF-IDF vectorizer to convert text into numerical features.
# max_features is set to a reasonable number to keep the model size manageable.
vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
X = vectorizer.fit_transform(df['processed_text'])
y = df['TYPE']

# --- 4. Model Training (SVM) ---
print("Training the SVM model...")
# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Initialize and train the Support Vector Machine (SVM) classifier
# We use class_weight='balanced' to handle potential imbalances in Type A/B samples.
svm_model = SVC(kernel='linear', class_weight='balanced', probability=True)
svm_model.fit(X_train, y_train)

# --- 5. Model Evaluation ---
print("Evaluating model performance...")
y_pred = svm_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy on Test Set: {accuracy:.2f}")

# --- 6. Saving the Model and Vectorizer ---
print("Saving the trained model and vectorizer to disk...")
# We save both the model and the vectorizer so we can use them in our API.
with open('svm_personality_model.pkl', 'wb') as model_file:
    pickle.dump(svm_model, model_file)

with open('tfidf_vectorizer.pkl', 'wb') as vectorizer_file:
    pickle.dump(vectorizer, vectorizer_file)

print("\nTraining complete! 'svm_personality_model.pkl' and 'tfidf_vectorizer.pkl' have been saved.")
