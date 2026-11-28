# Student: Drizzle Mahajan
# Registration ID: GF202566203
# Group: P6
# Question Set: P6-Q14
# Movie Ratings and a Mini Recommender

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Step 1: Create the long DataFrame (user, movie, rating)
ratings = [
    ("Asha", "Inception", 5),
    ("Asha", "Dangal", 4),
    ("Asha", "Interstellar", 5),
    ("Asha", "3 Idiots", 3),

    ("Bunty", "Inception", 4),
    ("Bunty", "Interstellar", 5),
    ("Bunty", "Tenet", 4),
    ("Bunty", "Dangal", 2),

    ("Chitra", "Dangal", 5),
    ("Chitra", "3 Idiots", 5),
    ("Chitra", "Queen", 4),
    ("Chitra", "Inception", 2),

    ("Dev", "Tenet", 5),
    ("Dev", "Inception", 5),
    ("Dev", "Interstellar", 4),
    ("Dev", "Queen", 2),
    ("Dev", "Lagaan", 4),

    ("Esha", "Queen", 5),
    ("Esha", "Lagaan", 4),
    ("Esha", "3 Idiots", 4),
    ("Esha", "Dangal", 5)
]

df = pd.DataFrame(ratings, columns=["user", "movie", "rating"])
print("LONG DATAFRAME:")
print(df.to_string(index=False))

# Step 2: Pivot to a user x movie matrix.
# Unrated movies remain NaN.
pivot_table = df.pivot(index="user", columns="movie", values="rating")
print("\nUSER-MOVIE RATING MATRIX:")
print(pivot_table)

# Step 3: Mean-centre each user's ratings using broadcasting.
row_means = pivot_table.mean(axis=1)
mean_centered = pivot_table.sub(row_means, axis=0)

# Keep unrated entries as NaN during centring, then replace them with 0.
X = mean_centered.fillna(0).to_numpy()

print("\nMEAN-CENTRED MATRIX (NaN FILLED WITH 0):")
print(pd.DataFrame(X, index=pivot_table.index, columns=pivot_table.columns))

# Step 4: Compute cosine similarity using NumPy only.
norms = np.linalg.norm(X, axis=1)
similarity_matrix = (X @ X.T) / (norms[:, None] * norms[None, :])

similarity_df = pd.DataFrame(
    similarity_matrix,
    index=pivot_table.index,
    columns=pivot_table.index
)

print("\nUSER-USER COSINE SIMILARITY MATRIX:")
print(similarity_df.round(4))

# Step 5: Find the user most similar to Asha (excluding Asha herself).
asha_similarities = similarity_df.loc["Asha"].drop("Asha")
most_similar_user = asha_similarities.idxmax()
similarity_value = asha_similarities.max()

print("\nMOST SIMILAR USER TO ASHA:")
print(f"{most_similar_user} (similarity = {similarity_value:.4f})")

# Step 6: Recommend movies rated 4 or higher by that user
# which Asha has not rated.
recommended_movies = df[
    (df["user"] == most_similar_user) & (df["rating"] >= 4)
]["movie"].tolist()

asha_seen_movies = set(df[df["user"] == "Asha"]["movie"])
recommendations = [movie for movie in recommended_movies
                   if movie not in asha_seen_movies]

print("\nMOVIE RECOMMENDATIONS FOR ASHA:")
if recommendations:
    for movie in recommendations:
        print(movie)
else:
    print("No new recommendations found.")

# Step 7: Plot the user similarity matrix as a heatmap.
plt.figure(figsize=(8, 6))
sns.heatmap(
    similarity_df,
    annot=True,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    fmt=".2f",
    linewidths=0.5
)
plt.title("User Cosine Similarity - Movie Ratings")
plt.tight_layout()

plt.savefig(r"C:\Users\Dell Latitude\Downloads\similarity_heatmap.png")

plt.show()