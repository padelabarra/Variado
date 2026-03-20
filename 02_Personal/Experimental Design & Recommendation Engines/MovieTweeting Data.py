# Databricks notebook source
# MAGIC %md
# MAGIC #System Recommendations

# COMMAND ----------

# MAGIC %md
# MAGIC Project to create a recommendation system that uses all the data from the interactions and assets (articles, ratings, media) through the media

# COMMAND ----------

# MAGIC %md
# MAGIC ## Recommendations with MovieTweetings: Getting to Know The Data
# MAGIC
# MAGIC Throughout this lesson, you will be working with the [MovieTweetings Data](https://github.com/sidooms/MovieTweetings/tree/master/recsyschallenge2014).  To get started, you can read more about this project and the dataset from the [publication here](http://crowdrec2013.noahlab.com.hk/papers/crowdrec2013_Dooms.pdf).
# MAGIC
# MAGIC **Note:** There are solutions to each of the notebooks available by hitting the orange jupyter logo in the top left of this notebook.  Additionally, you can watch me work through the solutions on the screencasts that follow each workbook. 
# MAGIC
# MAGIC To get started, read in the libraries and the two datasets you will be using throughout the lesson using the code below.

# COMMAND ----------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tests as t

%matplotlib inline

# Read in the datasets
movies = pd.read_csv('/Workspace/Users/pdelabo@bci.cl/Personal/Experimental Design & Recommendation Engines/data/MovieTweeting Data/original_movies.dat',
                     delimiter='::',
                     header=None,
                     names=['movie_id', 'movie', 'genre'],
                     dtype={'movie_id': object}, engine='python')

reviews = pd.read_csv('/Workspace/Users/pdelabo@bci.cl/Personal/Experimental Design & Recommendation Engines/data/MovieTweeting Data/original_ratings.dat',
                      delimiter='::',
                      header=None,
                      names=['user_id', 'movie_id', 'rating', 'timestamp'],
                      dtype={'movie_id': object, 'user_id': object, 'timestamp': object},
                      engine='python')
# Reduce the size reviews dataset
#reviews = reviews.loc[:100000,:]

# COMMAND ----------

# MAGIC %md
# MAGIC ##1. Take a Look At The Data
# MAGIC Take a look at the data and use your findings to fill in the dictionary below with the correct responses to show your understanding of the data.

# COMMAND ----------

movies_sd = spark.createDataFrame(movies)
movies_sd.createOrReplaceTempView("movies")
reviews_sd = spark.createDataFrame(reviews)
reviews_sd.createOrReplaceTempView("reviews")

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC  *
# MAGIC from reviews where user_id = 2

# COMMAND ----------

# MAGIC %sql
# MAGIC select 
# MAGIC   count(*)                N_ratings,
# MAGIC   count(distinct user_id) N_users,
# MAGIC   (select count(*) from reviews where rating is null) as Missing,
# MAGIC   max(rating),
# MAGIC   min(rating),
# MAGIC   avg(rating)
# MAGIC from reviews

# COMMAND ----------

# MAGIC %md
# MAGIC ##2. Data Cleaning
# MAGIC Next, we need to pull some additional relevant information out of the existing columns.
# MAGIC
# MAGIC For each of the datasets, there are a couple of cleaning steps we need to take care of:
# MAGIC
# MAGIC Movies
# MAGIC Pull the date from the title and create new column
# MAGIC Dummy the date column with 1's and 0's for each century of a movie (1800's, 1900's, and 2000's)
# MAGIC Dummy column the genre with 1's and 0's for each genre
# MAGIC Reviews
# MAGIC Create a date out of time stamp
# MAGIC You can check your results against the header of my solution by running the cell below with the show_clean_dataframes function.

# COMMAND ----------

movies.display()

# COMMAND ----------

reviews.display()

# COMMAND ----------

import pandas as pd
import datetime

# Utilizar apply junto con datetime.fromtimestamp() para convertir la columna en formato de timestamp a formato de fecha y hora
reviews['datetime'] = reviews['timestamp'].apply(lambda x: datetime.datetime.fromtimestamp(int(x)))

# Imprimir el DataFrame resultante
reviews.display()

# COMMAND ----------

# number of different genres
genres = []
for val in movies.genre:
    try:
        genres.extend(val.split('|'))
    except AttributeError:
        pass

# we end up needing this later
genres = set(genres)
print("The number of genres is {}.".format(len(genres)))

# COMMAND ----------

# Function to split and return values for columns
def split_genres(val):
    try:
        if val.find(gene) >-1:
            return 1
        else:
            return 0
    except AttributeError:
        return 0

# Apply function for each genre
for gene in genres:        
    movies[gene] = movies['genre'].apply(split_genres)

movies['year'] = movies['movie'].str.extract(r'\((\d+)\)')
movies['1800'] = movies['year'].apply(lambda x: 1 if 1800 <= int(x) < 1900 else 0)
movies['1900'] = movies['year'].apply(lambda x: 1 if 1900 <= int(x) < 2000 else 0)
movies['2000'] = movies['year'].apply(lambda x: 1 if 2000 <= int(x) else 0)
movies.display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Knowledge Based Recommendations: Filtering the data
# MAGIC
# MAGIC Now that you have created the necessary columns we will be using throughout the rest of the lesson on creating recommendations, let's get started with the first of our recommendations.
# MAGIC
# MAGIC To get started, read in the libraries and the two datasets you will be using throughout the lesson using the code below.
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC #### Part I: How To Find The Most Popular Movies?
# MAGIC
# MAGIC For this notebook, we have a single task.  The task is that no matter the user, we need to provide a list of the recommendations based on simply the most popular items.
# MAGIC
# MAGIC For this task, we will consider what is "most popular" based on the following criteria:
# MAGIC
# MAGIC * A movie with the highest average rating is considered best
# MAGIC * With ties, movies that have more ratings are better
# MAGIC * A movie must have a minimum of 5 ratings to be considered among the best movies
# MAGIC * If movies are tied in their average rating and number of ratings, the ranking is determined by the movie that is the most recent rating
# MAGIC
# MAGIC With these criteria, the goal for this notebook is to take a **user_id** and provide back the **n_top** recommendations.  Use the function below as the scaffolding that will be used for all the future recommendations as well.
# MAGIC
# MAGIC Before you implement your code for `popular_recommendations` function, we will provide a helper function, called `create_ranked_df`. This helper function transforms `movies` and `reviews` dataframes into a `ranked_movies` dataframe of movies that are sorted by the highest average rating & time and have more than 4 ratings.

# COMMAND ----------

reviews.display()

# COMMAND ----------

# This helper function transforms `movies` and `reviews` dataframes
# into a `ranked_movies` dataframe of movies that are sorted 
# by the highest average rating & time and have more than 4 ratings.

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
        last_rating = pd.DataFrame(reviews.groupby('movie_id').max()['datetime'])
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

ranked_movies = create_ranked_df(movies, reviews)

# COMMAND ----------

ranked_movies

# COMMAND ----------

def popular_recommendations(user_id, n_top, ranked_movies):
    '''
    INPUT:
    user_id - the user_id (str) of the individual you are making recommendations for
    n_top - an integer of the number recommendations you want back
    ranked_movies - a dataframe from 

    OUTPUT:
    top_movies - a list of the n_top recommended movies by movie title in order best to worst
    '''
    top_movies = list(ranked_movies['movie'][:n_top])
    return top_movies
  
popular_recommendations('5', 10, ranked_movies)

# COMMAND ----------

def popular_recs_filtered(user_id, n_top, ranked_movies, years = None, genres = None):
    '''
    INPUT:
    user_id - the user_id (str) of the individual you are making recommendations for
    n_top - an integer of the number recommendations you want back
    ranked_movies - a dataframe from 

    OUTPUT:
    top_movies - a list of the n_top recommended movies by movie title in order best to worst
    '''
    ranked_movies = ranked_movies[ranked_movies['year'].isin(years)]
    num_genre_match = ranked_movies[genres].sum(axis = 1)
    ranked_movies = ranked_movies.loc[num_genre_match > 0, :]
    top_movies = list(ranked_movies['movie'][:n_top])
    return top_movies
  
popular_recs_filtered('1', 20, ranked_movies, years=['2015', '2016', '2017', '2018'], genres=['History'])

# COMMAND ----------

# MAGIC %md
# MAGIC ##Collaborative Filtering Recommendations: Similarty Based Metrics

# COMMAND ----------

# MAGIC %md
# MAGIC ### Measures of Similarity
# MAGIC
# MAGIC The first metrics we will look at have similar characteristics:
# MAGIC
# MAGIC 1. Pearson's Correlation Coefficient
# MAGIC 2. Spearman's Correlation Coefficient
# MAGIC 3. Kendall's Tau
# MAGIC
# MAGIC Let's take a look at each of these individually.
# MAGIC
# MAGIC ### Pearson's Correlation
# MAGIC
# MAGIC First, **Pearson's correlation coefficient** is a measure related to the strength and direction of a **linear** relationship.  
# MAGIC
# MAGIC If we have two vectors **x** and **y**, we can compare their individual elements in the following way to calculate Pearson's correlation coefficient:
# MAGIC
# MAGIC $$CORR(\textbf{x}, \textbf{y}) = \frac{\sum\limits_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum\limits_{i=1}^{n}(x_i-\bar{x})^2}\sqrt{\sum\limits_{i=1}^{n}(y_i-\bar{y})^2}} $$
# MAGIC
# MAGIC where 
# MAGIC
# MAGIC $$\bar{x} = \frac{1}{n}\sum\limits_{i=1}^{n}x_i$$
# MAGIC
# MAGIC 1. Write a function that takes in two vectors and returns the Pearson correlation coefficient.  You can then compare your answer to the built in function in numpy by using the assert statements in the following cell.

# COMMAND ----------

def pearson_corr(x, y):
    '''
    INPUT
    x - an array of matching length to array y
    y - an array of matching length to array x
    OUTPUT
    corr - the pearson correlation coefficient for comparing x and y
    '''
    # Compute Mean Values
    mean_x, mean_y = np.sum(x)/len(x), np.sum(y)/len(y) 
    
    x_diffs = x - mean_x
    y_diffs = y - mean_y
    numerator = np.sum(x_diffs*y_diffs)
    denominator = np.sqrt(np.sum(x_diffs**2))*np.sqrt(np.sum(y_diffs**2))
        
    corr = numerator/denominator
                            
    return corr       

# COMMAND ----------

# MAGIC %md
# MAGIC ### Spearman's Correlation
# MAGIC
# MAGIC Now, let's look at **Spearman's correlation coefficient**.  Spearman's correlation is what is known as a [non-parametric](https://en.wikipedia.org/wiki/Nonparametric_statistics) statistic, which is a statistic who's distribution doesn't depend parameters (statistics that follow normal distributions or binomial distributions are examples of parametric statistics).  
# MAGIC
# MAGIC Frequently non-parametric statistics are based on the ranks of data rather than the original values collected.  This happens to be the case with Spearman's correlation coefficient, which is calculated similarly to Pearson's correlation.  However, instead of using the raw data, we use the rank of each value.
# MAGIC
# MAGIC You can quickly change from the raw data to the ranks using the **.rank()** method as shown here:

# COMMAND ----------

# MAGIC %md
# MAGIC If we map each of our data to ranked data values as shown above:
# MAGIC
# MAGIC $$\textbf{x} \rightarrow \textbf{x}^{r}$$
# MAGIC $$\textbf{y} \rightarrow \textbf{y}^{r}$$
# MAGIC
# MAGIC Here, we let the **r** indicate these are ranked values (this is not raising any value to the power of r).  Then we compute Spearman's correlation coefficient as:
# MAGIC
# MAGIC $$SCORR(\textbf{x}, \textbf{y}) = \frac{\sum\limits_{i=1}^{n}(x^{r}_i - \bar{x}^{r})(y^{r}_i - \bar{y}^{r})}{\sqrt{\sum\limits_{i=1}^{n}(x^{r}_i-\bar{x}^{r})^2}\sqrt{\sum\limits_{i=1}^{n}(y^{r}_i-\bar{y}^{r})^2}} $$
# MAGIC
# MAGIC where 
# MAGIC
# MAGIC $$\bar{x}^r = \frac{1}{n}\sum\limits_{i=1}^{n}x^r_i$$
# MAGIC
# MAGIC `3.` Write a function that takes in two vectors and returns the Spearman correlation coefficient.  You can then compare your answer to the built in function in scipy stats by using the assert statements in the following cell.

# COMMAND ----------

def corr_spearman(x, y):
    '''
    INPUT
    x - an array of matching length to array y
    y - an array of matching length to array x
    OUTPUT
    corr - the spearman correlation coefficient for comparing x and y
    '''
    # Change each vector to ranked values
    x = x.rank()
    y = y.rank()
    
    # Compute Mean Values
    mean_x, mean_y = np.sum(x)/len(x), np.sum(y)/len(y) 
    
    x_diffs = x - mean_x
    y_diffs = y - mean_y
    numerator = np.sum(x_diffs*y_diffs)
    denominator = np.sqrt(np.sum(x_diffs**2))*np.sqrt(np.sum(y_diffs**2))
        
    corr = numerator/denominator
                            
    return corr  

# COMMAND ----------

# MAGIC %md
# MAGIC ### Kendall's Tau
# MAGIC
# MAGIC Kendall's tau is quite similar to Spearman's correlation coefficient.  Both of these measures are nonparametric measures of a relationship.  Specifically both Spearman and Kendall's coefficients are calculated based on ranking data and not the raw data.  
# MAGIC
# MAGIC Similar to both of the previous measures, Kendall's Tau is always between -1 and 1, where -1 suggests a strong, negative relationship between two variables and 1 suggests a strong, positive relationship between two variables.
# MAGIC
# MAGIC Though Spearman's and Kendall's measures are very similar, there are statistical advantages to choosing Kendall's measure in that Kendall's Tau has smaller variability when using larger sample sizes.  However Spearman's measure is more computationally efficient, as Kendall's Tau is O(n^2) and Spearman's correlation is O(nLog(n)). You can find more on this topic in [this thread](https://www.researchgate.net/post/Does_Spearmans_rho_have_any_advantage_over_Kendalls_tau).
# MAGIC
# MAGIC Let's take a closer look at exactly how this measure is calculated.  Again, we want to map our data to ranks:
# MAGIC
# MAGIC $$\textbf{x} \rightarrow \textbf{x}^{r}$$
# MAGIC $$\textbf{y} \rightarrow \textbf{y}^{r}$$
# MAGIC
# MAGIC Then we calculate Kendall's Tau as:
# MAGIC
# MAGIC $$TAU(\textbf{x}, \textbf{y}) = \frac{2}{n(n -1)}\sum_{i < j}sgn(x^r_i - x^r_j)sgn(y^r_i - y^r_j)$$
# MAGIC
# MAGIC Where $sgn$ takes the the sign associated with the difference in the ranked values.  An alternative way to write 
# MAGIC
# MAGIC $$sgn(x^r_i - x^r_j)$$ 
# MAGIC
# MAGIC is in the following way:
# MAGIC
# MAGIC $$
# MAGIC  \begin{cases} 
# MAGIC       -1  & x^r_i < x^r_j \\
# MAGIC       0 & x^r_i = x^r_j \\
# MAGIC       1 & x^r_i > x^r_j 
# MAGIC    \end{cases}
# MAGIC $$
# MAGIC
# MAGIC Therefore the possible results of 
# MAGIC
# MAGIC $$sgn(x^r_i - x^r_j)sgn(y^r_i - y^r_j)$$
# MAGIC
# MAGIC are only 1, -1, or 0, which are summed to give an idea of the propotion of times the ranks of **x** and **y** are pointed in the right direction.
# MAGIC
# MAGIC `5.` Write a function that takes in two vectors and returns Kendall's Tau.  You can then compare your answer to the built in function in scipy stats by using the assert statements in the following cell.

# COMMAND ----------

def kendalls_tau(x, y):
    '''
    INPUT
    x - an array of matching length to array y
    y - an array of matching length to array x
    OUTPUT
    tau - the kendall's tau for comparing x and y
    '''    
    # Change each vector to ranked values
    x = x.rank()
    y = y.rank()
    n = len(x)
     
    sum_vals = 0
    # Compute Mean Values
    for i, (x_i, y_i) in enumerate(zip(x, y)):
        for j, (x_j, y_j) in enumerate(zip(x, y)):
            if i < j:
                sum_vals += np.sign(x_i - x_j)*np.sign(y_i - y_j)
                        
    tau = 2*sum_vals/(n*(n-1))
    
    return tau

# COMMAND ----------

# MAGIC %md
# MAGIC ### Distance Measures
# MAGIC
# MAGIC Each of the above measures are considered measures of correlation.  Similarly, there are distance measures (of which there are many).  [This is a great article](http://dataaspirant.com/2015/04/11/five-most-popular-similarity-measures-implementation-in-python/) on some popular distance metrics.  In this notebook, we will be looking specifically at two of these measures.  
# MAGIC
# MAGIC 1. Euclidean Distance
# MAGIC 2. Manhattan Distance
# MAGIC
# MAGIC Different than the three measures you built functions for, these two measures take on values between 0 and potentially infinity.  Measures that are closer to 0 imply that two vectors are more similar to one another.  The larger these values become, the more dissimilar two vectors are to one another.
# MAGIC
# MAGIC Choosing one of these two `distance` metrics vs. one of the three `similarity` above is often a matter of personal preference, audience, and data specificities.  You will see in a bit a case where one of these measures (euclidean or manhattan distance) is optimal to using Pearson's correlation coefficient.
# MAGIC
# MAGIC ### Euclidean Distance
# MAGIC
# MAGIC Euclidean distance can also just be considered as straight-line distance between two vectors.
# MAGIC
# MAGIC For two vectors **x** and **y**, we can compute this as:
# MAGIC
# MAGIC $$ EUC(\textbf{x}, \textbf{y}) = \sqrt{\sum\limits_{i=1}^{n}(x_i - y_i)^2}$$
# MAGIC
# MAGIC ### Manhattan Distance
# MAGIC
# MAGIC Different from euclidean distance, Manhattan distance is a 'manhattan block' distance from one vector to another.  Therefore, you can imagine this distance as a way to compute the distance between two points when you are not able to go through buildings.
# MAGIC
# MAGIC Specifically, this distance is computed as:
# MAGIC
# MAGIC $$ MANHATTAN(\textbf{x}, \textbf{y}) = \sqrt{\sum\limits_{i=1}^{n}|x_i - y_i|}$$
# MAGIC
# MAGIC Using each of the above, write a function for each to take two vectors and compute the euclidean and manhattan distances.
# MAGIC
# MAGIC
# MAGIC <img src="images/distances.png">
# MAGIC
# MAGIC You can see in the above image, the **blue** line gives the **Manhattan** distance, while the **green** line gives the **Euclidean** distance between two points.
# MAGIC
# MAGIC `7.` Use the below cell to complete a function for each distance metric.  Then test your functions against the built in values using the below.

# COMMAND ----------

def eucl_dist(x, y):
    '''
    INPUT
    x - an array of matching length to array y
    y - an array of matching length to array x
    OUTPUT
    euc - the euclidean distance between x and y
    '''  
    return np.linalg.norm(x - y)
    
def manhat_dist(x, y):
    '''
    INPUT
    x - an array of matching length to array y
    y - an array of matching length to array x
    OUTPUT
    manhat - the manhattan distance between x and y
    '''  
    return sum(abs(e - s) for s, e in zip(x, y))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Recommendations with MovieTweetings: Collaborative Filtering
# MAGIC
# MAGIC One of the most popular methods for making recommendations is **collaborative filtering**.  In collaborative filtering, you are using the collaboration of user-item recommendations to assist in making new recommendations.  
# MAGIC
# MAGIC There are two main methods of performing collaborative filtering:
# MAGIC
# MAGIC 1. **Neighborhood-Based Collaborative Filtering**, which is based on the idea that we can either correlate items that are similar to provide recommendations or we can correlate users to one another to provide recommendations.
# MAGIC
# MAGIC 2. **Model Based Collaborative Filtering**, which is based on the idea that we can use machine learning and other mathematical models to understand the relationships that exist amongst items and users to predict ratings and provide ratings.
# MAGIC
# MAGIC
# MAGIC In this notebook, you will be working on performing **neighborhood-based collaborative filtering**.  There are two main methods for performing collaborative filtering:
# MAGIC
# MAGIC 1. **User-based collaborative filtering:** In this type of recommendation, users related to the user you would like to make recommendations for are used to create a recommendation.
# MAGIC
# MAGIC 2. **Item-based collaborative filtering:** In this type of recommendation, first you need to find the items that are most related to each other item (based on similar ratings).  Then you can use the ratings of an individual on those similar items to understand if a user will like the new item.
# MAGIC
# MAGIC In this notebook you will be implementing **user-based collaborative filtering**.  However, it is easy to extend this approach to make recommendations using **item-based collaborative filtering**.  First, let's read in our data and necessary libraries.
# MAGIC
# MAGIC **NOTE**: Because of the size of the datasets, some of your code cells here will take a while to execute, so be patient!

# COMMAND ----------

# MAGIC %md
# MAGIC ### Measures of Similarity
# MAGIC
# MAGIC When using **neighborhood** based collaborative filtering, it is important to understand how to measure the similarity of users or items to one another.  
# MAGIC
# MAGIC There are a number of ways in which we might measure the similarity between two vectors (which might be two users or two items).  In this notebook, we will look specifically at two measures used to compare vectors:
# MAGIC
# MAGIC * **Pearson's correlation coefficient**
# MAGIC
# MAGIC Pearson's correlation coefficient is a measure of the strength and direction of a linear relationship. The value for this coefficient is a value between -1 and 1 where -1 indicates a strong, negative linear relationship and 1 indicates a strong, positive linear relationship. 
# MAGIC
# MAGIC If we have two vectors x and y, we can define the correlation between the vectors as:
# MAGIC
# MAGIC
# MAGIC $$CORR(x, y) = \frac{\text{COV}(x, y)}{\text{STDEV}(x)\text{ }\text{STDEV}(y)}$$
# MAGIC
# MAGIC where 
# MAGIC
# MAGIC $$\text{STDEV}(x) = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})^2}$$
# MAGIC
# MAGIC and 
# MAGIC
# MAGIC $$\text{COV}(x, y) = \frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})$$
# MAGIC
# MAGIC where n is the length of the vector, which must be the same for both x and y and $\bar{x}$ is the mean of the observations in the vector.  
# MAGIC
# MAGIC We can use the correlation coefficient to indicate how alike two vectors are to one another, where the closer to 1 the coefficient, the more alike the vectors are to one another.  There are some potential downsides to using this metric as a measure of similarity.  You will see some of these throughout this workbook.
# MAGIC
# MAGIC
# MAGIC * **Euclidean distance**
# MAGIC
# MAGIC Euclidean distance is a measure of the straightline distance from one vector to another.  Because this is a measure of distance, larger values are an indication that two vectors are different from one another (which is different than Pearson's correlation coefficient).
# MAGIC
# MAGIC Specifically, the euclidean distance between two vectors x and y is measured as:
# MAGIC
# MAGIC $$ \text{EUCL}(x, y) = \sqrt{\sum_{i=1}^{n}(x_i - y_i)^2}$$
# MAGIC
# MAGIC Different from the correlation coefficient, no scaling is performed in the denominator.  Therefore, you need to make sure all of your data are on the same scale when using this metric.
# MAGIC
# MAGIC **Note:** Because measuring similarity is often based on looking at the distance between vectors, it is important in these cases to scale your data or to have all data be in the same scale.  In this case, we will not need to scale data because they are all on a 10 point scale, but it is always something to keep in mind!
# MAGIC
# MAGIC ------------
# MAGIC
# MAGIC ### User-Item Matrix
# MAGIC
# MAGIC In order to calculate the similarities, it is common to put values in a matrix.  In this matrix, users are identified by each row, and items are represented by columns.  
# MAGIC
# MAGIC
# MAGIC ![alt text](images/userxitem.png "User Item Matrix")
# MAGIC

# COMMAND ----------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tests as t

%matplotlib inline

# Read in the datasets
movies = pd.read_csv('/Workspace/Users/pdelabo@bci.cl/Personal/Experimental Design & Recommendation Engines/data/MovieTweeting Data/movies_clean.csv',
                     delimiter=',',
                     dtype={'movie_id': object, 'user_id':int, 'rating': int}, engine='python')

reviews = pd.read_csv('/Workspace/Users/pdelabo@bci.cl/Personal/Experimental Design & Recommendation Engines/data/MovieTweeting Data/reviews_clean.csv',
                      delimiter=',',
                      dtype={'movie_id': object, 'user_id': object, 'timestamp': object},
                      engine='python')

# COMMAND ----------

user_items = reviews[['user_id', 'movie_id', 'rating']]
user_items.head()

# COMMAND ----------

# Create user-by-item matrix
user_by_movie = user_items.pivot_table(index='user_id', columns='movie_id', values='rating')
#pivot_df = user_items.groupby(['user_id', 'movie_id'])['rating'].max().unstack()
# Impresión del DataFrame pivot
print(user_by_movie)

# COMMAND ----------

# Create a dictionary with users and corresponding movies seen

def movies_watched(user_id):
    '''
    INPUT:
    user_id - the user_id of an individual as int
    OUTPUT:
    movies - an array of movies the user has watched
    '''
    # Implement your code here
    user_row = user_by_movie.loc[user_id]
    movies = user_row.dropna().index.tolist()

    return movies


def create_user_movie_dict():
    '''
    INPUT: None
    OUTPUT: movies_seen - a dictionary where each key is a user_id and the value is an array of movie_ids
    
    Creates the movies_seen dictionary
    '''
    # Implement your code here
    movies_seen = {}

    for user_id in pivot_df.index:
      movies_seen[user_id] = movies_watched(user_id)
    
    return movies_seen

movies_seen = create_user_movie_dict()

# COMMAND ----------

movies_seen

# COMMAND ----------

# Remove individuals who have watched 2 or fewer movies - don't have enough data to make recs

def create_movies_to_analyze(movies_seen, lower_bound=2):
    '''
    INPUT:  
    movies_seen - a dictionary where each key is a user_id and the value is an array of movie_ids
    lower_bound - (an int) a user must have more movies seen than the lower bound to be added to the movies_to_analyze dictionary

    OUTPUT: 
    movies_to_analyze - a dictionary where each key is a user_id and the value is an array of movie_ids
    
    The movies_seen and movies_to_analyze dictionaries should be the same except that the output dictionary has removed 
    
    '''
    movies_to_analyze = {}
    # Implement your code here
    for user_id in movies_seen.keys():
      if len(movies_seen[user_id]) <= lower_bound:
        pass
      else:
        movies_to_analyze[user_id] = movies_seen[user_id]
  
    return movies_to_analyze

movies_to_analyze = create_movies_to_analyze(movies_seen)

# COMMAND ----------

print(movies_to_analyze['2'])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Calculating User Similarities
# MAGIC
# MAGIC Now that you have set up the **movies_to_analyze** dictionary, it is time to take a closer look at the similarities between users. Below is the pseudocode for how I thought about determining the similarity between users:
# MAGIC
# MAGIC ```
# MAGIC for user1 in movies_to_analyze
# MAGIC     for user2 in movies_to_analyze
# MAGIC         see how many movies match between the two users
# MAGIC         if more than two movies in common
# MAGIC             pull the overlapping movies
# MAGIC             compute the distance/similarity metric between ratings on the same movies for the two users
# MAGIC             store the users and the distance metric
# MAGIC ```
# MAGIC
# MAGIC However, this took a very long time to run, and other methods of performing these operations did not fit on the workspace memory!
# MAGIC
# MAGIC Therefore, rather than creating a dataframe with all possible pairings of users in our data, your task for this question is to look at a few specific examples of the correlation between ratings given by two users.  For this question consider you want to compute the [correlation](https://pandas.pydata.org/pandas-docs/stable/generated/pandas.DataFrame.corr.html) between users.
# MAGIC
# MAGIC `4.` Using the **movies_to_analyze** dictionary and **user_by_movie** dataframe, create a function that computes the correlation between the ratings of similar movies for two users.  Then use your function to compare your results to ours using the tests below.  

# COMMAND ----------

def compute_correlation(user1, user2):
    '''
    INPUT
    user1 - int user_id
    user2 - int user_id
    OUTPUT
    the correlation between the matching ratings between the two users
    '''
    user_1 = str(user1)
    user_2 = str(user2)
    comunes = [movie_1 for movie_1 in movies_to_analyze[user_1] if movie_1 in movies_to_analyze[user_2]]
    if len(comunes) > 2:
      x = user_items[(user_items['user_id'] == user_1) & (user_items['movie_id'].isin(comunes))].rating
      y = user_items[(user_items['user_id'] == user_2) & (user_items['movie_id'].isin(comunes))].rating
      #corr = pearson_corr(x, y)
      corr = np.corrcoef(x, y)

    else:
      corr = None
    
    return corr[0][1] #return the correlation

# COMMAND ----------

compute_correlation(35,51)

# COMMAND ----------

def compute_euclidean_dist(user1, user2):
    '''
    INPUT
    user1 - int user_id
    user2 - int user_id
    OUTPUT
    the euclidean distance between user1 and user2
    '''
    # Implement your code here
    user_1 = str(user1)
    user_2 = str(user2)
    movies1 = movies_to_analyze[user_1]
    movies2 = movies_to_analyze[user_2]
    sim_movs = np.intersect1d(movies1, movies2, assume_unique=True)
    dist = np.linalg.norm(user_by_movie.loc[user_1, sim_movs] - user_by_movie.loc[user_2, sim_movs])
    return dist #return the euclidean distance

# COMMAND ----------

round(compute_euclidean_dist(2,6), 2)

# COMMAND ----------

dist = list()
dist.append(['user1', 'user2', 'eucl_dist'])

for i in user_by_movie.index:
  for j in user_by_movie.index:
    if i != j and i != 1:
      dist.append([i, j, compute_euclidean_dist(i,j)])


# COMMAND ----------

# MAGIC %md
# MAGIC ### Using the Nearest Neighbors to Make Recommendations
# MAGIC
# MAGIC In the previous question, you read in **df_dists**. Therefore, you have a measure of distance between each user and every other user. This dataframe holds every possible pairing of users, as well as the corresponding euclidean distance.
# MAGIC
# MAGIC Because of the **NaN** values that exist within the correlations of the matching ratings for many pairs of users, as we discussed above, we will proceed using **df_dists**. You will want to find the users that are 'nearest' each user.  Then you will want to find the movies the closest neighbors have liked to recommend to each user.
# MAGIC
# MAGIC I made use of the following objects:
# MAGIC
# MAGIC * df_dists (to obtain the neighbors)
# MAGIC * user_items (to obtain the movies the neighbors and users have rated)
# MAGIC * movies (to obtain the names of the movies)
# MAGIC
# MAGIC `7.` Complete the functions below, which allow you to find the recommendations for any user.  There are five functions which you will need:
# MAGIC
# MAGIC * **find_closest_neighbors** - this returns a list of user_ids from closest neighbor to farthest neighbor using euclidean distance
# MAGIC
# MAGIC
# MAGIC * **movies_liked** - returns an array of movie_ids
# MAGIC
# MAGIC
# MAGIC * **movie_names** - takes the output of movies_liked and returns a list of movie names associated with the movie_ids
# MAGIC
# MAGIC
# MAGIC * **make_recommendations** - takes a user id and goes through closest neighbors to return a list of movie names as recommendations
# MAGIC
# MAGIC
# MAGIC * **all_recommendations** = loops through every user and returns a dictionary of with the key as a user_id and the value as a list of movie recommendations

# COMMAND ----------

# Don't change the code here
# This loads our solution dataframe with every possible user pairings
df_dists = pd.read_csv('df_dists.csv')
del df_dists['Unnamed: 0']
df_dists.dropna(inplace=True)

# COMMAND ----------

def find_closest_neighbors(user):
    '''
    INPUT:
        user - (int) the user_id of the individual you want to find the closest users
    OUTPUT:
        closest_neighbors - an array of the id's of the users sorted from closest to farthest away
    '''
    # Implement your code here
    closest_users = df_dists[df_dists['user1']==user].sort_values(by='eucl_dist').iloc[1:]['user2']
    closest_neighbors = np.array(closest_users)
    return closest_neighbors
    
    
    
def movies_liked(user_id, min_rating=7):
    '''
    INPUT:
    user_id - the user_id of an individual as int
    min_rating - the minimum rating considered while still a movie is still a "like" and not a "dislike"
    OUTPUT:
    movies_liked - an array of movies the user has watched and liked
    '''
    # Implement your code here
    movies_liked = np.array(user_items.query('user_id == @user_id and rating > (@min_rating -1)')['movie_id'])    
    return movies_liked



def movie_names(movie_ids):
    '''
    INPUT
    movie_ids - a list of movie_ids
    OUTPUT
    movies - a list of movie names associated with the movie_ids
    
    '''
    movie_lst = list(movies[movies['movie_id'].isin(movie_ids)]['movie'])
   
    return movie_lst
    
    
def make_recommendations(user, num_recs=10):
    '''
    INPUT:
        user - (int) a user_id of the individual you want to make recommendations for
        num_recs - (int) number of movies to return
    OUTPUT:
        recommendations - a list of movies - if there are "num_recs" recommendations return this many
                          otherwise return the total number of recommendations available for the "user"
                          which may just be an empty list
    '''
    # I wanted to make recommendations by pulling different movies than the user has already seen
    # Go in order from closest to farthest to find movies you would recommend
    # I also only considered movies where the closest user rated the movie as a 9 or 10
    
    # movies_seen by user (we don't want to recommend these)
    movies_seen = movies_watched(user)
    closest_neighbors = find_closest_neighbors(user)
    
    # Keep the recommended movies here
    recs = np.array([])
    
    # Go through the neighbors and identify movies they like the user hasn't seen
    for neighbor in closest_neighbors:
        neighbs_likes = movies_liked(neighbor)
        
        #Obtain recommendations for each neighbor
        new_recs = np.setdiff1d(neighbs_likes, movies_seen, assume_unique=True)
        
        # Update recs with new recs
        recs = np.unique(np.concatenate([new_recs, recs], axis=0))
        
        # If we have enough recommendations exit the loop
        if len(recs) > num_recs-1:
            break
    
    # Pull movie titles using movie ids
    recommendations = movie_names(recs)
    
    return recommendations

def all_recommendations(num_recs=10):
    '''
    INPUT 
        num_recs (int) the (max) number of recommendations for each user
    OUTPUT
        all_recs - a dictionary where each key is a user_id and the value is an array of recommended movie titles
    '''
    
    # All the users we need to make recommendations for
    users = np.unique(df_dists['user1'])
    n_users = len(users)
    
    #Store all recommendations in this dictionary
    all_recs = dict()
    
    # Make the recommendations for each user
    for user in users:
        all_recs[user] = make_recommendations(user, num_recs)
    
    return all_recs

all_recs = all_recommendations(10)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Content Based Recommendations
# MAGIC
# MAGIC In the previous notebook, you were introduced to a way to make recommendations using collaborative filtering.  However, using this technique there are a large number of users who were left without any recommendations at all.  Other users were left with fewer than the ten recommendations that were set up by our function to retrieve...
# MAGIC
# MAGIC In order to help these users out, let's try another technique **content based** recommendations.  Let's start off where we were in the previous notebook.

# COMMAND ----------

!pip install progressbar

# COMMAND ----------

# MAGIC %md
# MAGIC ### Similarities
# MAGIC
# MAGIC In the collaborative filtering sections, you became quite familiar with different methods of determining the similarity (or distance) of two users.  We can perform similarities based on content in much the same way.  
# MAGIC
# MAGIC In many cases, it turns out that one of the fastest ways we can find out how similar items are to one another (when our matrix isn't totally sparse like it was in the earlier section) is by simply using matrix multiplication.  If you are not familiar with this, an explanation is available [here by 3blue1brown](https://www.youtube.com/watch?v=LyGKycYT2v0) and another quick explanation is provided [on the post here](https://math.stackexchange.com/questions/689022/how-does-the-dot-product-determine-similarity).
# MAGIC
# MAGIC For us to pull out a matrix that describes the movies in our dataframe in terms of content, we might just use the indicator variables related to **year** and **genre** for our movies.  
# MAGIC
# MAGIC Then we can obtain a matrix of how similar movies are to one another by taking the dot product of this matrix with itself.  Notice in the below that the dot product where our 1 values overlap gives a value of 2 indicating higher similarity.  In the second dot product, the 1 values don't match up.  This leads to a dot product of 0 indicating lower similarity.
# MAGIC
# MAGIC <img src="images/dotprod1.png" alt="Dot Product" height="500" width="500">
# MAGIC
# MAGIC We can perform the dot product on a matrix of movies with content characteristics to provide a movie by movie matrix where each cell is an indication of how similar two movies are to one another.  In the below image, you can see that movies 1 and 8 are most similar, movies 2 and 8 are most similar and movies 3 and 9 are most similar for this subset of the data.  The diagonal elements of the matrix will contain the similarity of a movie with itself, which will be the largest possible similarity (which will also be the number of 1's in the movie row within the orginal movie content matrix.
# MAGIC
# MAGIC <img src="images/moviemat.png" alt="Dot Product" height="500" width="500">
# MAGIC
# MAGIC
# MAGIC `3.` Create a numpy array that is a matrix of indicator variables related to year (by century) and movie genres by movie.  Perform the dot prodoct of this matrix with itself (transposed) to obtain a similarity matrix of each movie with every other movie.  The final matrix should be 31245 x 31245.

# COMMAND ----------

movies_content = movies.iloc[:, 5:]
movies_content.head()

# COMMAND ----------

movie_content = np.array(movies_content)
dot_prod_movies = movie_content.dot(np.transpose(np.array(movie_content)))

# COMMAND ----------

print(dot_prod_movies)

# COMMAND ----------

# MAGIC %md
# MAGIC ### For Each User...
# MAGIC
# MAGIC
# MAGIC Now that you have a matrix where each user has their ratings ordered.  You also have a second matrix where movies are each axis, and the matrix entries are larger where the two movies are more similar and smaller where the two movies are dissimilar.  This matrix is a measure of content similarity. Therefore, it is time to get to the fun part.
# MAGIC
# MAGIC For each user, we will perform the following:
# MAGIC
# MAGIC     i. For each movie, find the movies that are most similar that the user hasn't seen.
# MAGIC
# MAGIC     ii. Continue through the available, rated movies until 10 recommendations or until there are no additional movies.
# MAGIC
# MAGIC As a final note, you may need to adjust the criteria for 'most similar' to obtain 10 recommendations.  As a first pass, I used only movies with the highest possible similarity to one another as similar enough to add as a recommendation.
# MAGIC
# MAGIC `3.` In the below cell, complete each of the functions needed for making content based recommendations.

# COMMAND ----------

def find_similar_movies(movie_id):
    '''
    INPUT
    movie_id - a movie_id 
    OUTPUT
    similar_movies - an array of the most similar movies by title
    '''
    # Implement your code here
    movie_idx = np.where(movies['movie_id'] == movie_id)[0][0]
    similar_idxs = np.where(dot_prod_movies[movie_idx] == np.max(dot_prod_movies[movie_idx]))[0]
    similar_movies = np.array(movies.iloc[similar_idxs, ]['movie'])
    return similar_movies
    
    
def get_movie_names(movie_ids):
    '''
    INPUT
    movie_ids - a list of movie_ids
    OUTPUT
    movies - a list of movie names associated with the movie_ids
    
    '''
    # Implement your code here
    movie_lst = list(movies[movies['movie_id'].isin(movie_ids)]['movie'])
    return movie_lst

def make_recs():
    '''
    INPUT
    None
    OUTPUT
    recs - a dictionary with keys of the user and values of the recommendations
    '''
    
    # Create dictionary to return with users and ratings
    recs = defaultdict(set)
    # How many users for progress bar
    n_users = len(users)

    
    # Create the progressbar
    cnter = 0
    bar = progressbar.ProgressBar(maxval=n_users+1, widgets=[progressbar.Bar('=', '[', ']'), ' ', progressbar.Percentage()])
    bar.start()
    
    # For each user
    for user in users:
        
        # Update the progress bar
        cnter+=1 
        bar.update(cnter)

        # Pull only the reviews the user has seen
        reviews_temp = ranked_reviews[ranked_reviews['user_id'] == user]
        movies_temp = np.array(reviews_temp['movie_id'])
        movie_names = np.array(get_movie_names(movies_temp))

        # Look at each of the movies (highest ranked first), 
        # pull the movies the user hasn't seen that are most similar
        # These will be the recommendations - continue until 10 recs 
        # or you have depleted the movie list for the user
        for movie in movies_temp:
            rec_movies = find_similar_movies(movie)
            temp_recs = np.setdiff1d(rec_movies, movie_names)
            recs[user].update(temp_recs)

            # If there are more than 
            if len(recs[user]) > 9:
                break

    bar.finish()
    
    return recs

# COMMAND ----------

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
# MAGIC ## Implementing FunkSVD
# MAGIC
# MAGIC In this notebook we will take a look at writing our own function that performs FunkSVD, which will follow the steps you saw in the previous video.  If you find that you aren't ready to tackle this task on your own, feel free to skip to the following video where you can watch as I walk through the steps.
# MAGIC
# MAGIC To test our algorithm, we will run it on the subset of the data you worked with earlier.  Run the cell below to get started.

# COMMAND ----------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
import svd_tests as t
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
print(ratings_mat)