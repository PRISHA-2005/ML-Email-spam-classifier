import pandas as pd
import numpy as np

# -------------------- LOAD DATA --------------------
df = pd.read_csv('spam.csv', encoding='latin-1')

df = df[['v1', 'v2']]
df.columns = ['label', 'message']

df.dropna(inplace=True)

# -------------------- PREPROCESSING --------------------
import nltk
nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', str(text))
    text = text.lower()
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]
    return ' '.join(words)

df['cleaned'] = df['message'].apply(clean_text)

# -------------------- FEATURE EXTRACTION --------------------
from sklearn.feature_extraction.text import CountVectorizer

cv = CountVectorizer(max_features=5000)
X = cv.fit_transform(df['cleaned']).toarray()

y = df['label'].map({'ham': 0, 'spam': 1})

# -------------------- TRAIN TEST SPLIT --------------------
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------- MODEL TRAINING --------------------
from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB()
model.fit(X_train, y_train)

# -------------------- EVALUATION --------------------
from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# -------------------- PREDICTION --------------------
def predict_spam(text):
    text = clean_text(text)
    vector = cv.transform([text]).toarray()
    result = model.predict(vector)
    return "Spam" if result[0] == 1 else "Not Spam"

print("\nTest Results:")
print("Message 1:", predict_spam("Congratulations! You won a free lottery"))
print("Message 2:", predict_spam("Hey, are we meeting tomorrow?"))

# -------------------- BAR CHART (AT END) --------------------
import matplotlib.pyplot as plt

plt.figure()
df['label'].replace({'ham': 'Not Spam', 'spam': 'Spam'}).value_counts().plot(kind='bar')

plt.title("Spam vs Not Spam Distribution")
plt.xlabel("Category")
plt.ylabel("Count")

plt.savefig("barchart.png")

print("\nBar chart saved as barchart.png")