import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib

# Load data.csv
df = pd.read_csv('data.csv')

# Prepare features and labels
X = df['feedback']
y = df['sentiment']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(max_features=1000, stop_words='english')),
    ('classifier', MultinomialNB())
])

# Train model
pipeline.fit(X_train, y_train)

# Save model
joblib.dump(pipeline, 'sentiment_model.pkl')
print("Model trained and saved as 'sentiment_model.pkl'")
print(f"Test accuracy: {pipeline.score(X_test, y_test):.2f}")