# Movie Recommend

# dependencies
import nltk
from nltk.stem import PorterStemmer
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# read data
data = pd.read_csv("./DATA/moviesData.csv")

# Data Information
print(data.head())
data.info()
print("Data Shape:",data.shape)

# Steming
ps = PorterStemmer()
def stem(text):
    y = list()
    for i in text.split():
        y.append(ps.stem(i))
    return " ".join(y)

# converting text into stemed text

# print(stem("in the 22nd century, a paraplegic marine is dispatched to the moon pandora on a unique mission, but becomes torn between following orders and protecting an alien civilization. action adventure fantasy sciencefiction cultureclash future spacewar spacecolony society spacetravel futuristic romance space alien tribe alienplanet cgi marine soldier battle loveaffair antiwar powerrelations mindandsoul 3d samworthington zoesaldana sigourneyweaver jamescameron"))

data['tags'] = data['tags'].apply(stem)
print(data['tags'][7])

# Count Vectorization
cv = CountVectorizer(max_features=5000, stop_words='english')
vector =  cv.fit_transform(data['tags']).toarray()
# print(vector)
# print(vector[0])

print("Feature Name")
print(cv.get_feature_names_out())

# Distance between each vector
similarity = cosine_similarity(vector)
print(similarity)
# print(similarity[0])
# for fiest movie
print('Movie recommendation based on vectors')
print(sorted(list(enumerate(similarity[0])),reverse=True,key=lambda x:x[1])[1:6])

# return 5 similar movies
def recommend(movie):
    print("\n\nMovies Similar to ", movie)
    movieIndex = data[data['title']==movie].index[0]
    distances = similarity[movieIndex]
    movieList = sorted(list(enumerate(distances)),reverse=True,key=lambda x:x[1])[1:6]

    for i in movieList:
        print(data.iloc[i[0]].title)

# print(data.iloc[0].title)
# in lower case
recommend('avatar')
recommend('falcon rising')