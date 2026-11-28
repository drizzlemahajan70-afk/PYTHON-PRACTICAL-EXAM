# PYTHON-PRACTICAL-EXAM

Student Name: Drizzle Mahajan

Registration ID: GF202566203

Group: P6

Question Set: P6-Q14

University: Shoolini University



# Problem Statement

In this assignment, we have to create a simple movie recommendation system using Python.

The main aim of this program is to recommend movies to a user named Asha based on the movie ratings given by different users.

We are given ratings of five users: Asha, Bunty, Chitra, Dev and Esha. We have to compare their movie preferences and find which user has the most similar taste to Asha.

After finding the most similar user, we recommend movies that this user has rated 4 or higher and that Asha has not watched yet.

We also have to display the similarity between all users using a heatmap.

# Follow-up Questions and Answers

# B1. Which user is most similar to Asha and what is the similarity value? Which movie(s) did you recommend to her?

Answer:

Bunty is the most similar user to Asha, with a cosine similarity value of 0.4323. Bunty rated Tenet 4 stars, and Asha has not watched this movie. Therefore, Tenet is recommended to Asha.

# B2. Explain the shapes of norms[:, None] and norms[None, :] and how they produce a 5 × 5 matrix. Why do we mean-centre ratings before computing similarity?

Answer:

The norms array has a shape of (5,) because there are five users.

norms[:, None] changes its shape to (5, 1), while norms[None, :] changes its shape to (1, 5).

When these two arrays are multiplied using NumPy broadcasting, they produce a 5 × 5 matrix. This matrix contains the product of the norms of every pair of users.

We mean-centre ratings by subtracting each user's average rating from their individual ratings. This helps compare users based on their movie preferences rather than their overall rating habits.

# LLM Prompt Used

I used ChatGPT to understand the assignment requirements and get help with writing and explaining the Python program.

The prompt used was:

Solve my Python practical assignment P6-Q14, Movie Ratings and a Mini Recommender using Python. Use Pandas to create a long DataFrame and pivot it into a user-movie matrix. Use NumPy broadcasting to mean-centre ratings while preserving NaN values, then fill missing values with 0. Calculate cosine similarity using NumPy only. Find the most similar user to Asha and recommend movies rated 4 or higher that Asha has not watched. Finally, create a heatmap using Seaborn and explain both follow-up questions.

