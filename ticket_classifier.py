import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# load dataset
data = pd.read_csv("dataset.csv")

# clean text
def clean_text(text):
    text = text.lower()
    text = re.sub('[^a-zA-Z]', ' ', text)
    return text

data["clean_text"] = data["ticket_text"].apply(clean_text)

# split features and labels
X = data["clean_text"]
y = data["category"]

# convert text to numbers
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

# split training and testing data
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2)

# train model
model = MultinomialNB()
model.fit(X_train, y_train)

# test model
predictions = model.predict(X_test)

print("Model Accuracy:", accuracy_score(y_test, predictions))

# test new ticket
ticket = ["My internet is not working"]

ticket_vec = vectorizer.transform(ticket)

prediction = model.predict(ticket_vec)

print("Predicted Category:", prediction[0])