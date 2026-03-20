# Databricks notebook source
# MAGIC %md
# MAGIC #Matrix Factorization for Recommendation

# COMMAND ----------

# MAGIC %md
# MAGIC ## Singular Value Decomposition
# MAGIC
# MAGIC So far in this lesson, you have gained some exposure to Singular Value Decomposition.  In this notebook, you will get some hands on practice with this technique.
# MAGIC
# MAGIC Let's get started by reading in our libraries and setting up the data we will be using throughout this notebook
# MAGIC
# MAGIC `1.` Run the cell below to create the **user_movie_subset** dataframe.  This will be the dataframe you will be using for the first part of this notebook.

# COMMAND ----------

!pip install svd_tests

# COMMAND ----------

# MAGIC %md
# MAGIC ###Introduction SVD

# COMMAND ----------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline

# Read in the datasets
movies = pd.read_csv('/Workspace/Users/pdelabo@bci.cl/Personal/Experimental Design & Recommendation Engines/data/MovieTweeting Data/movies_clean.csv')
reviews = pd.read_csv('/Workspace/Users/pdelabo@bci.cl/Personal/Experimental Design & Recommendation Engines/data/MovieTweeting Data/reviews_clean.csv')

del movies['Unnamed: 0']
del reviews['Unnamed: 0']

# Create user-by-item matrix
user_items = reviews[['user_id', 'movie_id', 'rating']]
user_by_movie = user_items.groupby(['user_id', 'movie_id'])['rating'].max().unstack()

user_movie_subset = user_by_movie[[75314,  68646, 99685]].dropna(axis=0)
print(user_movie_subset.shape)
print(user_movie_subset)

# COMMAND ----------

# MAGIC %md
# MAGIC Now that you have a little more context about the matrix we will be performing Singular Value Decomposition on, we're going to do just that.  To get started, let's remind ourselves about the dimensions of each of the matrices we are going to get back.   Essentially, we are going to split the **user_movie_subset** matrix into three matrices:
# MAGIC
# MAGIC $$ U \Sigma V^T $$
# MAGIC
# MAGIC
# MAGIC `3.` Given what you learned about in the previous parts of this lesson, provide the dimensions for each of the matrices specified above using the dictionary below.

# COMMAND ----------

u, s, vt = np.linalg.svd(user_movie_subset)
u.shape, s.shape, vt.shape

# COMMAND ----------

# MAGIC %md
# MAGIC Looking at the dimensions of the three returned objects, we can see the following:
# MAGIC
# MAGIC  1. The u matrix is a square matrix with the number of rows and columns equaling the number of users. 
# MAGIC
# MAGIC  2. The v transpose matrix is also a square matrix with the number of rows and columns equaling the number of items.
# MAGIC
# MAGIC  3. The sigma matrix is actually returned as just an array with 4 values.  
# MAGIC
# MAGIC  In order to set up the matrices in a way that they can be multiplied together, we have a few steps to perform: 
# MAGIC
# MAGIC  1. Turn sigma into a square matrix with the number of latent features we would like to keep. 
# MAGIC
# MAGIC  2. Change the columns of u and the rows of v transpose to match this number of dimensions. 
# MAGIC
# MAGIC  If we would like to exactly re-create the user-movie matrix, we could choose to keep all of the latent features.

# COMMAND ----------

# MAGIC %md
# MAGIC `5.` Use the thoughts from the above question to create **u**, **s**, and **vt** with four latent features.  When you have all three matrices created correctly, run the test below to show that the dot product of the three matrices creates the original user-movie matrix.  The matrices should have the following dimensions:
# MAGIC
# MAGIC $$ U_{n x k} $$
# MAGIC
# MAGIC $$\Sigma_{k x k} $$
# MAGIC
# MAGIC $$V^T_{k x m} $$
# MAGIC
# MAGIC where:
# MAGIC
# MAGIC 1. n is the number of users
# MAGIC 2. k is the number of latent features to keep (4 for this case)
# MAGIC 3. m is the number of movies
# MAGIC

# COMMAND ----------

# Change the dimensions of u, s, and vt as necessary to use three latent features
# update the shape of u and store in u_new
u = pd.DataFrame(u)
u_new = u.iloc[:, :3]

# Conviértelo en una matriz diagonal
s_new = np.diag(s)

# Because we are using 3 latent features and there are only 3 movies, 
# vt and vt_new are the same
vt_new = vt

# COMMAND ----------

# MAGIC %md
# MAGIC It turns out that the sigma matrix can actually tell us how much of the **original variability in the user-movie matrix is captured by each latent feature**.  The total amount of **variability to be explained is the sum of the squared diagonal elements**.  The amount of variability explained by the first componenet is the square of the first value in the diagonal.   
# MAGIC
# MAGIC `6.` Using the above information, can you determine the amount of variability in the original user-movie matrix that can be explained by only using the first two components? Use the cell below for your work, and then test your answer against the solution with the following cell.

# COMMAND ----------

total_var = np.sum(s**2)
var_exp_comp1_and_comp2 = s[0]**2 + s[1]**2
perc_exp = round(var_exp_comp1_and_comp2/total_var*100, 2)
print("The total variance in the original matrix is {}.".format(total_var))
print("Ther percentage of variability captured by the first two components is {}%.".format(perc_exp))

# COMMAND ----------

# MAGIC %md
# MAGIC `7.` Similar to in the previous question, change the shapes of your u, sigma, and v transpose matrices.  However, this time consider only using the first 2 components to reproduce the user-movie matrix instead of all 3. After you have your matrices set up, check your matrices against the solution by running the tests.  The matrices should have the following dimensions:
# MAGIC
# MAGIC $$ U_{n x k} $$
# MAGIC
# MAGIC $$\Sigma_{k x k} $$
# MAGIC
# MAGIC $$V^T_{k x m} $$
# MAGIC
# MAGIC where:
# MAGIC
# MAGIC 1. n is the number of users
# MAGIC 2. k is the number of latent features to keep (2 for this case)
# MAGIC 3. m is the number of movies

# COMMAND ----------

# Change the dimensions of u, s, and vt as necessary to use three latent features
# update the shape of u and store in u_new
k = 2
u_df = pd.DataFrame(u)
u_2 = u_df.iloc[:, :k]

# Conviertelo en una matriz diagonal
s_aux = s[0:k]
s_2 = np.diag(s_aux)
print(s_2)

# Because we are using 3 latent features and there are only 3 movies, 
# vt and vt_new are the same
vt_df = pd.DataFrame(vt)
vt_aux = vt_df.iloc[:k, :]
vt_2 = vt_aux
print(vt_2)

# COMMAND ----------

# MAGIC %md
# MAGIC `8.` When using all 4 latent features, we saw that we could exactly reproduce the user-movie matrix.  Now that we only have 2 latent features, we might measure how well we are able to reproduce the original matrix by looking at the sum of squared errors from each rating produced by taking the dot product as compared to the actual rating.  Find the sum of squared error based on only the two latent features, and use the following cell to test against the solution. 

# COMMAND ----------

pred_ratings = np.dot(np.dot(u_2, s_2), vt_2)
u_new = u[:, :len(s)]
sum_square_errs = np.sum(np.sum((user_movie_subset - pred_ratings)**2))

# COMMAND ----------

# Check against the solution
assert np.round(sum_square_errs, 2)==1.2, "Oops!  That doesn't look quite right.  You should return a single number for the whole matrix."
print("That looks right!  Nice job!")

# COMMAND ----------

# This line adds one nan value as the very first entry in our matrix
user_movie_subset.iloc[0, 0] = np.nan

# Try svd with this new matrix
u, s, vt = #implement your code here

# COMMAND ----------

# This line adds one nan value as the very first entry in our matrix
user_movie_subset.iloc[0, 0] = np.nan

# Try svd with this new matrix
u, s, vt = np.linalg.svd(user_movie_subset)

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC **Even with just one nan value we cannot perform SVD!  This is going to be a huge problem, because our real dataset has nan values everywhere!  This is where FunkSVD comes in to help.** 

# COMMAND ----------

# MAGIC %md
# MAGIC ##FunkSVD

# COMMAND ----------

# MAGIC %md
# MAGIC ### Implementing FunkSVD
# MAGIC
# MAGIC In this notebook we will take a look at writing our own function that performs FunkSVD, which will follow the steps you saw in the previous video.  If you find that you aren't ready to tackle this task on your own, feel free to skip to the following video where you can watch as I walk through the steps.
# MAGIC
# MAGIC To test our algorithm, we will run it on the subset of the data you worked with earlier.  Run the cell below to get started.

# COMMAND ----------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
#import svd_tests as t
%matplotlib inline

# Read in the datasets
movies = pd.read_csv('/Workspace/Users/pdelabo@bci.cl/Personal/Experimental Design & Recommendation Engines/data/MovieTweeting Data/movies_clean.csv')
reviews = pd.read_csv('/Workspace/Users/pdelabo@bci.cl/Personal/Experimental Design & Recommendation Engines/data/MovieTweeting Data/reviews_clean.csv')

del movies['Unnamed: 0']
del reviews['Unnamed: 0']

# Create user-by-item matrix
user_items = reviews[['user_id', 'movie_id', 'rating', 'timestamp']]
user_by_movie = user_items.groupby(['user_id', 'movie_id'])['rating'].max().unstack()

# Create data subset
user_movie_subset = user_by_movie[[75314,  68646, 99685]].dropna(axis=0)
ratings_mat = np.matrix(user_movie_subset)
print(pd.DataFrame(ratings_mat))

# COMMAND ----------

# MAGIC %md
# MAGIC `1.` You will use the **user_movie_subset** matrix to show that your FunkSVD algorithm will converge.  In the below cell, use the comments and document string to assist you as you complete writing your own function to complete FunkSVD.  You may also want to try to complete the funtion on your own without the assistance of comments.  You may feel free to remove and add to the function in any way that gets you a working solution! 
# MAGIC
# MAGIC **Notice:** There isn't a sigma matrix in this version of matrix factorization.

# COMMAND ----------

def FunkSVD(ratings_mat, latent_features=4, learning_rate=0.0001, iters=100):
  '''
  This function performs matrix factorization using a basic form of FunkSVD with no regularization
  
  INPUT:
  ratings_mat - (numpy array) a matrix with users as rows, movies as columns, and ratings as values
  latent_features - (int) the number of latent features used
  learning_rate - (float) the learning rate 
  iters - (int) the number of iterations
  
  OUTPUT:
  user_mat - (numpy array) a user by latent feature matrix
  movie_mat - (numpy array) a latent feature by movie matrix
  '''
  
  # Set up useful values to be used through the rest of the function
  n_users = ratings_mat.shape[0]
  n_movies = ratings_mat.shape[1]
  num_ratings = np.count_nonzero(~np.isnan(ratings_mat))
  
  # initialize the user and movie matrices with random values
  # helpful link: https://numpy.org/doc/stable/reference/random/generated/numpy.random.rand.html
  user_mat = np.random.rand(n_users, latent_features)
  movie_mat = np.random.rand(latent_features, n_movies)
  
  # initialize sse at 0 for first iteration
  sse_accum = 0
  
  # keep track of iteration and MSE
  print("Optimizaiton Statistics")
  print("Iterations | Mean Squared Error ")
  
  # for each iteration
  for iteration in range(iters):
    # update our sse
    old_sse = sse_accum
    sse_accum = 0
    for i in range(n_users):
        for j in range(n_movies):
            if ratings_mat[i, j] > 0:   
                diff = ratings_mat[i, j] - np.dot(user_mat[i, :], movie_mat[:, j])
                sse_accum += diff**2
                for k in range(latent_features):
                    user_mat[i, k] += learning_rate  *(2*diff*movie_mat[k, j])
                    movie_mat[k, j] += learning_rate  *(2*diff*user_mat[i, k])
    print("%d \t\t %f" % (iteration+1, sse_accum / num_ratings))
  return user_mat, movie_mat 

# COMMAND ----------

# MAGIC %md
# MAGIC `2.` Try out your function on the **user_movie_subset** dataset.  First try 3 latent features, a learning rate of 0.005, and 10 iterations.  When you take the dot product of the resulting U and V matrices, how does the resulting **user_movie** matrix compare to the original subset of the data?

# COMMAND ----------

user_mat, movie_mat = FunkSVD(ratings_mat, 3, 0.005, 10)
# use your function with 3 latent features, lr of 0.005 and 10 iterations


# COMMAND ----------

print(np.dot(user_mat, movie_mat))
print(ratings_mat)

# COMMAND ----------

# MAGIC %md
# MAGIC The last time we placed an **np.nan** value into this matrix the entire svd algorithm in python broke.  Let's see if that is still the case using your FunkSVD function.  In the below cell, I have placed a nan into the first cell of your numpy array.  
# MAGIC
# MAGIC `4.` Use 3 latent features, a learning rate of 0.005, and 450 iterations.  Are you able to run your SVD without it breaking (something that was not true about the python built in)?  Do you get a prediction for the nan value?  What is your prediction for the missing value? Use the cells below to answer these questions.

# COMMAND ----------

ratings_mat[0, 0] = np.nan
ratings_mat

# COMMAND ----------

# run SVD on the matrix with the missing value
user_mat, movie_mat = FunkSVD(ratings_mat, 3, 0.005, 450)#use your function with 3 latent features, lr of 0.005 and 450 iterations

# COMMAND ----------

preds = np.dot(user_mat, movie_mat)
print("The predicted value for the missing rating is: {}".format(preds[0,0]))
print()
print("That's right! You just predicted a rating for a user-movie pair that was never rated!")
print("But if you look in the original matrix, this was actually a value of 7. Not bad!")

# COMMAND ----------

# MAGIC %md
# MAGIC Now let's extend this to a more realistic example. Unfortunately, running this function on your entire user-movie matrix is still not something you likely want to do on your local machine.  However, we can see how well this example extends to 1000 users.  In the above portion, you were using a very small subset of data with no missing values.
# MAGIC
# MAGIC `5.` Given the size of this matrix, this will take quite a bit of time.  Consider the following hyperparameters: 3 latent features, 0.005 learning rate, and 500 iterations.  Grab a snack, take a walk, and this should be done running in a bit.

# COMMAND ----------

# Setting up a matrix of the first 1000 users with movie ratings
first_500_users = np.matrix(user_by_movie.head(500))

# perform funkSVD on the matrix of the top 500 users
user_mat, movie_mat = FunkSVD(first_1000_users, 3, 0.005, 500)
#fit to 1000 users with 3 latent features, lr of 0.005, and 500 iterations

# COMMAND ----------

# MAGIC %md
# MAGIC `6.` Now that you have a set of predictions for each user-movie pair.  Let's answer a few questions about your results. Provide the correct values to each of the variables below, and check your solutions using the tests below.

# COMMAND ----------

# How many actual ratings exist in first_1000_users
num_ratings = np.count_nonzero(~np.isnan(first_1000_users))
print("The number of actual ratings in the first_1000_users is {}.".format(num_ratings))
print()

# How many ratings did we make for user-movie pairs that didn't have ratings
ratings_for_missing = first_1000_users.shape[0]*first_1000_users.shape[1] - num_ratings
print("The number of ratings made for user-movie pairs that didn't have ratings is {}".format(ratings_for_missing))

# COMMAND ----------

# Test your results against the solution
assert num_ratings == 14287, "Oops!  The number of actual ratings doesn't quite look right."
assert ratings_for_missing == 13835713, "Oops!  The number of movie-user pairs that you made ratings for that didn't actually have ratings doesn't look right."

# Make sure you made predictions on all the missing user-movie pairs
preds = np.dot(user_mat, movie_mat)
assert np.isnan(preds).sum() == 0
print("Nice job!  Looks like you have predictions made for all the missing user-movie pairs! But I still have one question... How good are they?")

# COMMAND ----------

# MAGIC %md
# MAGIC ### How Are We Doing?
# MAGIC
# MAGIC In the last notebook, you created a working version of SVD for situations even when there are tons of missing values.  This is awesome!  The question now is how well does this solution work?
# MAGIC
# MAGIC In this notebook, we are going to simulate exactly what we would do in the real world to tune our recommender.  
# MAGIC
# MAGIC Run the cell below to read in the data and get started.

# COMMAND ----------

def create_train_test(reviews, order_by, training_size, testing_size):
    '''    
    INPUT:
    reviews - (pandas df) dataframe to split into train and test
    order_by - (string) column name to sort by
    training_size - (int) number of rows in training set
    testing_size - (int) number of columns in the test set
    
    OUTPUT:
    training_df -  (pandas df) dataframe of the training set
    validation_df - (pandas df) dataframe of the test set
    '''
    # Implement your code here
    reviews.sort_values(by = order_by, inplace = True)
    reviews = reviews.iloc[:10000]
    training_df = reviews.iloc[:training_size]
    validation_df = reviews.iloc[training_size:]
    
    return training_df, validation_df

# COMMAND ----------

# Use our function to create training and test datasets
train_df, val_df = create_train_test(reviews, 'date', 8000, 2000)
print(train_df.shape[0])

# COMMAND ----------

# Make sure the dataframes we are using are the right shape
assert train_df.shape[0] == 8000, "The number of rows doesn't look right in the training dataset."
assert val_df.shape[0] == 2000, "The number of rows doesn't look right in the validation dataset"
assert str(train_df.tail(1)['date']).split()[1] == '2013-07-19', "The last date in the training dataset doesn't look like what we expected."
assert str(val_df.tail(1)['date']).split()[1] == '2013-08-18', "The last date in the validation dataset doesn't look like what we expected."
print("Nice job!  Looks like you have written a function that provides training and validation dataframes for you to use in the next steps.")

# COMMAND ----------

# MAGIC %md
# MAGIC In the real world, we might have all of the data up to this final date in the training data.  Then we want to see how well we are doing for each of the new ratings, which show up in the test data.
# MAGIC
# MAGIC Below is a working example of the function created in the previous example you can use (or you can replace with your own).
# MAGIC
# MAGIC `2.`  Fit the function to the training data with the following hyperparameters: 15 latent features, a learning rate of 0.005, and 300 iterations. This will take some time to run, so you may choose fewer latent features, a higher learning rate, or fewer iteratios if you want to speed up the process.  
# MAGIC
# MAGIC **Note:** Again, this might be a good time to take a phone call, go for a walk, or just take a little break.

# COMMAND ----------

# Create user-by-item matrix - nothing to do here
train_user_item = train_df[['user_id', 'movie_id', 'rating', 'timestamp']]
train_data_df = train_user_item.groupby(['user_id', 'movie_id'])['rating'].max().unstack()
train_data_np = np.array(train_data_df)

# Fit FunkSVD with the specified hyper parameters to the training data
user_mat, movie_mat = FunkSVD(train_data_np, 
                              latent_features=15, 
                              learning_rate=0.005, 
                              iters=300)

# COMMAND ----------

# MAGIC %md
# MAGIC Now that you have created the **user_mat** and **movie_mat**, we can use this to make predictions for how users would rate movies, by just computing the dot product of the row associated with a user and the column associated with the movie.
# MAGIC
# MAGIC `3.` Use the comments in the function below to complete the **predict_rating** function.

# COMMAND ----------

def predict_rating(user_matrix, movie_matrix, user_id, movie_id):
    '''
    INPUT:
    user_matrix - user by latent factor matrix
    movie_matrix - latent factor by movie matrix
    user_id - the user_id from the reviews df
    movie_id - the movie_id according the movies df
    
    OUTPUT:
    pred - the predicted rating for user_id-movie_id according to FunkSVD
    '''
    # Create series of users and movies in the right order
    user_ids_series = np.array(train_data_df.index)
    movie_ids_series = np.array(train_data_df.columns)
    
    # User row and Movie Column
    user_row = np.where(user_ids_series == user_id)[0][0]
    movie_col = np.where(movie_ids_series == movie_id)[0][0]
    
    # Take dot product of that row and column in U and V to make prediction
    pred = np.dot(user_matrix[user_row, :], movie_matrix[:, movie_col])
    
    return pred

# COMMAND ----------

# Test your function with the first user-movie in the user-movie matrix (notice this is a nan)
pred_val = predict_rating(user_mat, movie_mat, 2625, 169547)
pred_val

# COMMAND ----------

def print_prediction_summary(user_id, movie_id, prediction):
    '''
    INPUT:
    user_id - the user_id from the reviews df
    movie_id - the movie_id according the movies df
    prediction - the predicted rating for user_id-movie_id
    '''
    movie_name = str(movies[movies['movie_id'] == movie_id]['movie']) [5:]
    movie_name = movie_name.replace('\nName: movie, dtype: object', '')
    print("For user {} we predict a {} rating for the movie {}.".format(user_id, round(prediction, 2), str(movie_name)))

# COMMAND ----------

# Test your function the the results of the previous function
print_prediction_summary(2625, 169547, pred_val)

# COMMAND ----------

# MAGIC %md
# MAGIC Now that we have the ability to make predictions, let's see how well our predictions do on the test ratings we already have.  This will give an indication of how well have captured the latent features, and our ability to use the latent features to make predictions in the future!
# MAGIC
# MAGIC `5.` For each of the user-movie rating in the **val_df** dataset, compare the actual rating given to the prediction you would make.  How do your predictions do?  Do you run into any problems?  If yes, what is the problem?  Use the document strings and comments below to assist as you work through these questions.

# COMMAND ----------

def validation_comparison(val_df, num_preds):
    '''
    INPUT:
    val_df - the validation dataset created in the third cell above
    num_preds - (int) the number of rows (going in order) you would like to make predictions for
    
    OUTPUT:
    Nothing returned - print a statement about the prediciton made for each row of val_df from row 0 to num_preds
    '''
    val_users = np.array(val_df['user_id'])
    val_movies = np.array(val_df['movie_id'])
    val_ratings = np.array(val_df['rating'])
    
    
    for idx in range(num_preds):
        try:
            pred = predict_rating(user_mat, movie_mat, val_users[idx], val_movies[idx])
            print("The actual rating for user {} on movie {} is {}.\n While the predicted rating is {}."
                  .format(val_users[idx], val_movies[idx], val_ratings[idx], round(pred))) 
        except IndexError:
            continue

        
# Perform the predicted vs. actual for the first 10 rows.  How does it look?
validation_comparison(val_df, 10)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Cold Start Problem
# MAGIC
# MAGIC In the previous notebook, you learned about the **Cold Start Problem** first hand. In cases where you are introduced to a new user or new movie, collaborative flitering is not helpful as a technique to make predictions.
# MAGIC
# MAGIC Instead, you will need to use one of the techniques from the previous lesson like content based recommendations for new items or rank based recommendations for new users.  
# MAGIC
# MAGIC As a final step to completing out our recommendation system, we will build in these edge cases. Run the cell below to get started.
# MAGIC
# MAGIC ### Matrix Factorization - Collaborative Filtering Where Possible
# MAGIC
# MAGIC Notice the following information is available by running the below cell:
# MAGIC
# MAGIC `1.` **reviews** - a dataframe of reviews
# MAGIC
# MAGIC `2.` **movies** - a dataframe of movies
# MAGIC
# MAGIC `3.` **create_train_test** - a function for creating the training and validation datasets
# MAGIC
# MAGIC `4.` **predict_rating** - a function that takes a user and movie and gives a prediction using FunkSVD
# MAGIC
# MAGIC `5.` **train_df** and **val_df** - the training and test datasets used in the previous notebook
# MAGIC
# MAGIC `6.` **user_mat** and **movie_mat** - the u and v matrices from FunkSVD
# MAGIC
# MAGIC `7.` **train_data_df** - a user-movie matrix with ratings where available.  FunkSVD was performed on this matrix

# COMMAND ----------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline
import pickle

# Read in the datasets
movies = pd.read_csv('movies_clean.csv')
reviews = pd.read_csv('reviews_clean.csv')

del movies['Unnamed: 0']
del reviews['Unnamed: 0']

def create_train_test(reviews, order_by, training_size, testing_size):
    '''    
    INPUT:
    reviews - (pandas df) dataframe to split into train and test
    order_by - (string) column name to sort by
    training_size - (int) number of rows in training set
    testing_size - (int) number of columns in the test set
    
    OUTPUT:
    training_df -  (pandas df) dataframe of the training set
    validation_df - (pandas df) dataframe of the test set
    '''
    reviews_new = reviews.sort_values(order_by)
    training_df = reviews_new.head(training_size)
    validation_df = reviews_new.iloc[training_size:training_size+testing_size]
    
    return training_df, validation_df

def predict_rating(user_matrix, movie_matrix, user_id, movie_id):
    '''
    INPUT:
    user_matrix - user by latent factor matrix
    movie_matrix - latent factor by movie matrix
    user_id - the user_id from the reviews df
    movie_id - the movie_id according the movies df
    
    OUTPUT:
    pred - the predicted rating for user_id-movie_id according to FunkSVD
    '''
    # Create series of users and movies in the right order
    user_ids_series = np.array(train_data_df.index)
    movie_ids_series = np.array(train_data_df.columns)
    
    # User row and Movie Column
    user_row = np.where(user_ids_series == user_id)[0][0]
    movie_col = np.where(movie_ids_series == movie_id)[0][0]
    
    # Take dot product of that row and column in U and V to make prediction
    pred = np.dot(user_matrix[user_row, :], movie_matrix[:, movie_col])
    
    return pred

# Use our function to create training and test datasets
train_df, val_df = create_train_test(reviews, 'date', 8000, 2000)

# Create user-by-item matrix - this will keep track of order of users and movies in u and v
train_user_item = train_df[['user_id', 'movie_id', 'rating', 'timestamp']]
train_data_df = train_user_item.groupby(['user_id', 'movie_id'])['rating'].max().unstack()
train_data_np = np.array(train_data_df)

# Read in user and movie matrices
user_file = open("user_matrix", 'rb')
user_mat = pickle.load(user_file)
user_file.close()

movie_file = open("movie_matrix", 'rb')
movie_mat = pickle.load(movie_file)
movie_file.close()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Cold Start Problem
# MAGIC
# MAGIC In the previous notebook, you learned about the **Cold Start Problem** first hand. In cases where you are introduced to a new user or new movie, collaborative flitering is not helpful as a technique to make predictions.
# MAGIC
# MAGIC Instead, you will need to use one of the techniques from the previous lesson like content based recommendations for new items or rank based recommendations for new users.  
# MAGIC
# MAGIC As a final step to completing out our recommendation system, we will build in these edge cases. Run the cell below to get started.
# MAGIC
# MAGIC ### Matrix Factorization - Collaborative Filtering Where Possible
# MAGIC
# MAGIC Notice the following information is available by running the below cell:
# MAGIC
# MAGIC `1.` **reviews** - a dataframe of reviews
# MAGIC
# MAGIC `2.` **movies** - a dataframe of movies
# MAGIC
# MAGIC `3.` **create_train_test** - a function for creating the training and validation datasets
# MAGIC
# MAGIC `4.` **predict_rating** - a function that takes a user and movie and gives a prediction using FunkSVD
# MAGIC
# MAGIC `5.` **train_df** and **val_df** - the training and test datasets used in the previous notebook
# MAGIC
# MAGIC `6.` **user_mat** and **movie_mat** - the u and v matrices from FunkSVD
# MAGIC
# MAGIC `7.` **train_data_df** - a user-movie matrix with ratings where available.  FunkSVD was performed on this matrix

# COMMAND ----------

# MAGIC %md
# MAGIC ### Cold Start Problem
# MAGIC
# MAGIC In the previous notebook, you learned about the **Cold Start Problem** first hand. In cases where you are introduced to a new user or new movie, collaborative flitering is not helpful as a technique to make predictions.
# MAGIC
# MAGIC Instead, you will need to use one of the techniques from the previous lesson like content based recommendations for new items or rank based recommendations for new users.  
# MAGIC
# MAGIC As a final step to completing out our recommendation system, we will build in these edge cases. Run the cell below to get started.
# MAGIC
# MAGIC ### Matrix Factorization - Collaborative Filtering Where Possible
# MAGIC
# MAGIC Notice the following information is available by running the below cell:
# MAGIC
# MAGIC `1.` **reviews** - a dataframe of reviews
# MAGIC
# MAGIC `2.` **movies** - a dataframe of movies
# MAGIC
# MAGIC `3.` **create_train_test** - a function for creating the training and validation datasets
# MAGIC
# MAGIC `4.` **predict_rating** - a function that takes a user and movie and gives a prediction using FunkSVD
# MAGIC
# MAGIC `5.` **train_df** and **val_df** - the training and test datasets used in the previous notebook
# MAGIC
# MAGIC `6.` **user_mat** and **movie_mat** - the u and v matrices from FunkSVD
# MAGIC
# MAGIC `7.` **train_data_df** - a user-movie matrix with ratings where available.  FunkSVD was performed on this matrix

# COMMAND ----------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
%matplotlib inline
import pickle

# Read in the datasets
movies = pd.read_csv('/Workspace/Users/pdelabo@bci.cl/Personal/Experimental Design & Recommendation Engines/data/MovieTweeting Data/movies_clean.csv')
reviews = pd.read_csv('/Workspace/Users/pdelabo@bci.cl/Personal/Experimental Design & Recommendation Engines/data/MovieTweeting Data/reviews_clean.csv')

del movies['Unnamed: 0']
del reviews['Unnamed: 0']

def create_train_test(reviews, order_by, training_size, testing_size):
    '''    
    INPUT:
    reviews - (pandas df) dataframe to split into train and test
    order_by - (string) column name to sort by
    training_size - (int) number of rows in training set
    testing_size - (int) number of columns in the test set
    
    OUTPUT:
    training_df -  (pandas df) dataframe of the training set
    validation_df - (pandas df) dataframe of the test set
    '''
    reviews_new = reviews.sort_values(order_by)
    training_df = reviews_new.head(training_size)
    validation_df = reviews_new.iloc[training_size:training_size+testing_size]
    
    return training_df, validation_df

def predict_rating(user_matrix, movie_matrix, user_id, movie_id):
    '''
    INPUT:
    user_matrix - user by latent factor matrix
    movie_matrix - latent factor by movie matrix
    user_id - the user_id from the reviews df
    movie_id - the movie_id according the movies df
    
    OUTPUT:
    pred - the predicted rating for user_id-movie_id according to FunkSVD
    '''
    # Create series of users and movies in the right order
    user_ids_series = np.array(train_data_df.index)
    movie_ids_series = np.array(train_data_df.columns)
    
    # User row and Movie Column
    user_row = np.where(user_ids_series == user_id)[0][0]
    movie_col = np.where(movie_ids_series == movie_id)[0][0]
    
    # Take dot product of that row and column in U and V to make prediction
    pred = np.dot(user_matrix[user_row, :], movie_matrix[:, movie_col])
    
    return pred

# Use our function to create training and test datasets
train_df, val_df = create_train_test(reviews, 'date', 8000, 2000)

# Create user-by-item matrix - this will keep track of order of users and movies in u and v
train_user_item = train_df[['user_id', 'movie_id', 'rating', 'timestamp']]
train_data_df = train_user_item.groupby(['user_id', 'movie_id'])['rating'].max().unstack()
train_data_np = np.array(train_data_df)

# Read in user and movie matrices
user_file = open("/Workspace/Users/pdelabo@bci.cl/Personal/Experimental Design & Recommendation Engines/data/MovieTweeting Data/user_matrix", 'rb')
user_mat = pickle.load(user_file)
user_file.close()
print(user_mat)

movie_file = open("/Workspace/Users/pdelabo@bci.cl/Personal/Experimental Design & Recommendation Engines/data/MovieTweeting Data/movie_matrix", 'rb')
movie_mat = pickle.load(movie_file)
movie_file.close()
print(movie_mat)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Validating Predictions
# MAGIC
# MAGIC Unfortunately, you weren't able to make predictions on every user-movie combination in the test set, as some of these users or movies were new.  
# MAGIC
# MAGIC However, you can validate your predictions for the user-movie pairs that do exist in the user_mat and movie_mat matrices.  
# MAGIC
# MAGIC `1.` Complete the function below to see how far off we were on average across all of the predicted ratings.

# COMMAND ----------

def validation_comparison(val_df, user_mat=user_mat, movie_mat=movie_mat):
    '''
    INPUT:
    val_df - the validation dataset created in the third cell above
    user_mat - U matrix in FunkSVD
    movie_mat - V matrix in FunkSVD
        
    OUTPUT:
    rmse - RMSE of how far off each value is from it's predicted value
    perc_rated - percent of predictions out of all possible that could be rated
    actual_v_pred - a 10 x 10 grid with counts for actual vs predicted values
    '''
        
    val_users = np.array(val_df['user_id'])
    val_movies = np.array(val_df['movie_id'])
    val_ratings = np.array(val_df['rating'])
    
    sse = 0
    num_rated = 0
    preds, acts = [], []
    actual_v_pred = np.zeros((10,10))
    for idx in range(len(val_users)):
        try:
            pred = predict_rating(user_mat, movie_mat, val_users[idx], val_movies[idx])
            sse += (val_ratings[idx] - pred)**2
            num_rated+=1
            preds.append(pred)
            acts.append(val_ratings[idx])
            actual_v_pred[11-int(val_ratings[idx]-1), int(round(pred)-1)]+=1
        
        except:
            continue
    
    rmse = np.sqrt(sse/num_rated)
    perc_rated = num_rated/len(val_users)
    return rmse, perc_rated, actual_v_pred, preds, acts

# COMMAND ----------

# How well did we do?
rmse, perc_rated, actual_v_pred, preds, acts = validation_comparison(val_df)
print(rmse, perc_rated)
sns.heatmap(actual_v_pred);
plt.xticks(np.arange(10), np.arange(1,11));
plt.yticks(np.arange(10), np.arange(1,11));
plt.xlabel("Predicted Values");
plt.ylabel("Actual Values");
plt.title("Actual vs. Predicted Values");

# COMMAND ----------

plt.figure(figsize=(8,8))
plt.hist(acts, density=True, alpha=.5, label='actual');
plt.hist(preds, density=True, alpha=.5, label='predicted');
plt.legend(loc=2, prop={'size': 15});
plt.xlabel('Rating');
plt.title('Predicted vs. Actual Rating');

# COMMAND ----------

# MAGIC %md
# MAGIC `2.` How many user-movie pairs were we unable to make predictions for?  Use the cell below to answer this question.

# COMMAND ----------

# From the above, this can be calculated as follows:
not_rated = int(len(val_df['rating'])*(1-perc_rated))
rated = int(len(val_df['rating'])*perc_rated)

print("Number not rated {}".format(not_rated))
print("Number rated {}.".format(rated))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Content Based For New Movies
# MAGIC
# MAGIC If all of the above went well, you will notice we still have work to do!  We need to bring in a few things we picked up from the last lesson to use for those new users and movies.  Below is the code used to make the content based recommendations, which found movies that were similar to one another.  This was from **5_Content_Based_Recommendations** in the previous lesson.
# MAGIC
# MAGIC The below function **find_similar_movies** will provide similar movies to any movie based only on content.  
# MAGIC
# MAGIC Run the cell below to gain access to the content based similarity functions.

# COMMAND ----------

# Subset so movie_content is only using the dummy variables for each genre and the 3 century based year dummy columns
movie_content = np.array(movies.iloc[:,4:])

# Take the dot product to obtain a movie x movie matrix of similarities
dot_prod_movies = movie_content.dot(np.transpose(movie_content))


def find_similar_movies(movie_id):
    '''
    INPUT
    movie_id - a movie_id 
    OUTPUT
    similar_movies - an array of the most similar movies by title
    '''
    # find the row of each movie id
    movie_idx = np.where(movies['movie_id'] == movie_id)[0][0]
    
    # find the most similar movie indices - to start I said they need to be the same for all content
    similar_idxs = np.where(dot_prod_movies[movie_idx] == np.max(dot_prod_movies[movie_idx]))[0]
    
    # pull the movie titles based on the indices
    similar_movies = np.array(movies.iloc[similar_idxs, ]['movie'])
    
    return similar_movies
    
    
def get_movie_names(movie_ids):
    '''
    INPUT
    movie_ids - a list of movie_ids
    OUTPUT
    movies - a list of movie names associated with the movie_ids
    
    '''
    movie_lst = list(movies[movies['movie_id'].isin(movie_ids)]['movie'])
   
    return movie_lst

# COMMAND ----------

# MAGIC %md
# MAGIC ### Rank Based For New Users
# MAGIC
# MAGIC From the above two code cells, we have a way to make recommendations for movie-user pairs that have ratings in any part of our user-movie matrix.  We also have a way to make ratings for movies that have never received a rating using movie similarities.
# MAGIC
# MAGIC In this last part here, we need a way to make recommendations to new users.  For this, our functions from **2_Most_Popular_Recommendations** in Lesson 1 will come in handy.  Run the cell below to have these functions available.
# MAGIC
# MAGIC Run the cell below to gain access to the rank based functions.

# COMMAND ----------

def create_ranked_df(movies, reviews):
        '''
        INPUT
        movies - the movies dataframe
        reviews - the reviews dataframe
        
        OUTPUT
        ranked_movies - a dataframe with movies that are sorted by highest avg rating, more reviews, 
                        then time, and must have more than 4 ratings
        '''
        
        # Pull the average ratings and number of ratings for each movie
        movie_ratings = reviews.groupby('movie_id')['rating']
        avg_ratings = movie_ratings.mean()
        num_ratings = movie_ratings.count()
        last_rating = pd.DataFrame(reviews.groupby('movie_id').max()['date'])
        last_rating.columns = ['last_rating']

        # Add Dates
        rating_count_df = pd.DataFrame({'avg_rating': avg_ratings, 'num_ratings': num_ratings})
        rating_count_df = rating_count_df.join(last_rating)

        # merge with the movies dataset
        movie_recs = movies.set_index('movie_id').join(rating_count_df)

        # sort by top avg rating and number of ratings
        ranked_movies = movie_recs.sort_values(['avg_rating', 'num_ratings', 'last_rating'], ascending=False)

        # for edge cases - subset the movie list to those with only 5 or more reviews
        ranked_movies = ranked_movies[ranked_movies['num_ratings'] > 4]
        
        return ranked_movies
    

def popular_recommendations(user_id, n_top, ranked_movies):
    '''
    INPUT:
    user_id - the user_id (str) of the individual you are making recommendations for
    n_top - an integer of the number recommendations you want back
    ranked_movies - a pandas dataframe of the already ranked movies based on avg rating, count, and time

    OUTPUT:
    top_movies - a list of the n_top recommended movies by movie title in order best to worst
    '''

    top_movies = list(ranked_movies['movie'][:n_top])

    return top_movies

# COMMAND ----------

# MAGIC %md
# MAGIC ### Now For Your Task
# MAGIC
# MAGIC The above cells set up everything we need to use to make predictions.  Your task is to write a function, which uses the above information as necessary to provide recommendations for every user in the **val_df** dataframe.  There isn't one right way to do this, but using a blend between the three could be your best bet.  
# MAGIC
# MAGIC You can see the blended approach I used in the video on the next page, but feel free to be creative with your solution!
# MAGIC
# MAGIC `3.` Use the function below along with the document strings to assist with completing the task for this notebook.  

# COMMAND ----------

def make_recommendations(_id, _id_type='movie', train_data=train_data_df, 
                         train_df=train_df, movies=movies, rec_num=5, user_mat=user_mat):
    '''
    INPUT:
    _id - either a user or movie id (int)
    _id_type - "movie" or "user" (str)
    train_data - dataframe of data as user-movie matrix
    train_df - dataframe of training data reviews
    movies - movies df
    rec_num - number of recommendations to return (int)
    user_mat - the U matrix of matrix factorization
    movie_mat - the V matrix of matrix factorization
    
    OUTPUT:
    recs - (array) a list or numpy array of recommended movies like the 
                   given movie, or recs for a user_id given
    '''
    # if the user is available from the matrix factorization data, 
    # I will use this and rank movies based on the predicted values
    # For use with user indexing
    val_users = train_data_df.index
    rec_ids = create_ranked_df(movies, train_df)
    
    if _id_type == 'user':
        if _id in train_data.index:
            # Get the index of which row the user is in for use in U matrix
            idx = np.where(val_users == _id)[0][0]
            
            # take the dot product of that row and the V matrix
            preds = np.dot(user_mat[idx,:],movie_mat)
            
            # pull the top movies according to the prediction
            indices = preds.argsort()[-rec_num:][::-1] #indices
            rec_ids = train_data_df.columns[indices]
            rec_names = get_movie_names(rec_ids)
            
        else:
            # if we don't have this user, give just top ratings back
            rec_names = popular_recommendations(_id, rec_num, rec_ids)
            
    # Find similar movies if it is a movie that is passed
    else:
        rec_ids = find_similar_movies(_id)
        rec_names = get_movie_names(rec_ids)
    
    return rec_ids, rec_names
  
def popular_recommendations(user_id, n_top, ranked_movies):
    '''
    INPUT:
    user_id - the user_id (str) of the individual you are making recommendations for
    n_top - an integer of the number recommendations you want back
    ranked_movies - a pandas dataframe of the already ranked movies based on avg rating, count, and time

    OUTPUT:
    top_movies - a list of the n_top recommended movies by movie title in order best to worst
    '''

    top_movies = list(ranked_movies['movie'][:n_top])

    return top_movies

# COMMAND ----------

make_recommendations(48, 'user')

# COMMAND ----------

# Make recommendations
user_recs_dict_with_top = dict()
for user_id in set(val_df['user_id']):
    user_recs_dict_with_top[user_id] = make_recommendations(user_id, 'user')[1]

# COMMAND ----------

cnter = 0
for user, rec in user_recs_dict_with_top.items():
    if cnter < 12:
        print("For user {}, our recommendations are: \n {}".format(user, rec))
        cnter+=1
    else:
        break