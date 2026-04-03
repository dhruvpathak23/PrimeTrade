import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load and Preprocess Data (Same as before)
print("Loading and merging data...")
df_sentiment = pd.read_csv('fear_greed_index.csv')
df_trades = pd.read_csv('historical_data.csv')

df_sentiment['date'] = pd.to_datetime(df_sentiment['date']).dt.date
df_trades['time'] = pd.to_datetime(df_trades['Timestamp IST'], format='%d-%m-%Y %H:%M')
df_trades['date'] = df_trades['time'].dt.date

df_merged = pd.merge(df_trades, df_sentiment, on='date', how='left')

# Keep only closed trades
df_closed = df_merged[df_merged['Closed PnL'].notna()].copy()
df_closed['is_profitable'] = (df_closed['Closed PnL'] > 0).astype(int)

# 2. Feature Selection for Machine Learning
print("Preparing features for the model...")
# We will use 'value' (the raw 0-100 index number) instead of classification for finer detail,
# along with trade Side, and the Size of the trade in USD.
features = ['Side', 'value', 'Size USD']
target = 'is_profitable'

# Drop rows where our chosen features might be missing
df_ml = df_closed.dropna(subset=features + [target]).copy()

# Convert categorical variables (like 'Side' = BUY/SELL) into numbers (0 or 1) using One-Hot Encoding
X = pd.get_dummies(df_ml[features], columns=['Side'], drop_first=True) 
y = df_ml[target]

# 3. Train/Test Split
# Split data: 80% for training the AI, 20% for testing its predictions
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train the Random Forest Model
print("Training Random Forest Classifier...")
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate the Model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy * 100:.2f}%\n")
print("Detailed Report:")
print(classification_report(y_test, predictions))

# 6. Feature Importance Visualization
# What does the AI think is the most important factor for a winning trade?
importances = model.feature_importances_
feature_names = X.columns

importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
importance_df = importance_df.sort_values(by='Importance', ascending=False)

plt.figure(figsize=(8, 5))
sns.barplot(data=importance_df, x='Importance', y='Feature', hue='Feature', palette='viridis', legend=False)
plt.title('What Drives Profitable Trades? (Feature Importance)')
plt.xlabel('Importance Score')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()