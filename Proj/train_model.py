
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from text_utils import preprocess


# 1. Load datasets

fake = pd.read_csv("Dataset/Fake.csv")
true = pd.read_csv("Dataset/True.csv")


# 2. Add labels

fake["label"] = 0   # Fake
true["label"] = 1   # Real

# 3. Combine + shuffle
data = pd.concat([fake, true], axis=0)
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# 4. Handle missing values

data["title"] = data["title"].fillna("")
data["text"] = data["text"].fillna("")

# 🔥 IMPORTANT: Combine title + text
data["content"] = data["title"] + " " + data["text"]


# 5. Preprocess text

data["content"] = data["content"].apply(preprocess)

# Remove empty rows
data = data[data["content"].str.strip() != ""]


# 6. Features & Labels

X = data["content"]
y = data["label"]


# 7. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")  



# 8. TF-IDF Vectorizer (Improved)

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7,
    max_features=5000,
    ngram_range=(1, 2)   # 🔥 Big improvement
)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_test_tfidf = vectorizer.transform(X_test)


# 9. Train Model

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)

model.fit(X_train_tfidf, y_train)

# 10. Prediction
y_pred = model.predict(X_test_tfidf)


# 11. Evaluation

print("✅ Accuracy:", accuracy_score(y_test, y_pred))

print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))


# 12. Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

print("\n📌 Confusion Matrix:\n", cm)

# Plot confusion matrix
plt.figure()
plt.imshow(cm, cmap='Blues') 
#plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xticks([0, 1], ["Fake", "Real"])
plt.yticks([0, 1], ["Fake", "Real"])
plt.xlabel("Predicted")
plt.ylabel("Actual")

# Add numbers inside matrix
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i][j])

plt.colorbar()
plt.savefig("confusion_matrix.png")

print("✅ Confusion matrix saved!")

# 13. Save model & vectorizer
joblib.dump(model, "lr_model.jb")
joblib.dump(vectorizer, "vectorizer.jb")

print("✅ Model & Vectorizer saved successfully!")

#fake_real_plot
data = pd.concat([fake, true])

counts = data["label"].value_counts()

plt.figure()
plt.bar(["Fake", "Real"], counts)
plt.title("Real vs Fake News Distribution")
plt.xlabel("News Type")
plt.ylabel("Count")
plt.savefig("class_distribution.png")
plt.show()

#Month_Plot
data["date"] = pd.to_datetime(data["date"], errors='coerce')

# Extract month-year
data["month"] = data["date"].dt.to_period("M")

# Count per month
monthly_counts = data["month"].value_counts().sort_index()

# Plot
plt.figure()
monthly_counts.plot(kind="line")

plt.title("Monthly News Trend")
plt.xlabel("Month")
plt.ylabel("Number of News Articles")
plt.xticks(rotation=45)

plt.show()