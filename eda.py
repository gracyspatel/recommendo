# MOVIE RECOMMENDATION SYSTEM

# dependencies
import ast
import pandas as pd
import matplotlib.pyplot as plt

# read dataset
data_credits = pd.read_csv("./DATA/tmdb_5000_credits.csv")
print(data_credits.head())
data_movies = pd.read_csv("./DATA/tmdb_5000_movies.csv")
print(data_movies.head())

# Understanding Data
print("Data Credit's Shape")
print(data_credits.shape)
print("Movie Data's Shape")
print(data_movies.shape)

# lower title case.
data_credits['title'] = data_credits['title'].str.strip().str.lower()
data_movies['title'] = data_movies['title'].str.strip().str.lower()

# merging data
data = data_movies.merge(data_credits, on='title')
# Shape after Merging
print("Data after Merging")
print(data.shape)

print(data.head())

# saving into csv
# data.to_csv('mearged.csv')
# print("File sucessfully saved!!")

# Columns
print("Column Names : ", data.columns.values)

# Checking null values
print("\nNull Values : ")
print(data.isnull().sum())
# data.dropna(inplace=True)

# Checking duplicated values
print("\nDuplicated Values : ")
print(data.duplicated().sum())

# print(data)

# # dropping Unnamed:0 column
# data.drop(columns=['id','solution_link','url','similar_questions'],axis=1,inplace=True)
# # similar questions can be useful for predicting next question  

# budget column -- not necessary
print("Describe")
print(data["budget"].describe())

# Visualization
non_zero_budget = data[data["budget"] > 0]["budget"]

plt.figure(figsize=(10,6))
plt.hist(non_zero_budget, bins=50, edgecolor='k')
plt.xlabel("Budget (in $)")
plt.ylabel("Number of Movies")
plt.title("Distribution of Movie Budgets (Non-zero)")
# plt.show()

plt.figure(figsize=(10,4))
plt.boxplot(non_zero_budget, vert=False)
plt.xlabel("Budget (in $)")
plt.title("Boxplot of Movie Budgets (Non-zero)")
# plt.show()

# Original Language values
# its a skewed data with english more 
# for general recommendation it will not be good idea to keep
# if needs personolized that user prefer English all the time thn we will keep it
print(data['original_language'].value_counts())

# original title and title is one and the same but other language might confuse
# we gonna remove original title

# popularity
# bad scaterring (lets skip it for now)
print(data["popularity"].describe())
print("Null Values")
print(data['popularity'].isnull().sum())
print("dtype:", data["popularity"].dtype)

plt.figure(figsize=(10,6))
plt.hist(data["popularity"], bins=50, edgecolor='k')
plt.xlabel("Popularity Score")
plt.ylabel("Number of Movies")
plt.title("Distribution of Movie Popularity")
# plt.show()

plt.figure(figsize=(10,4))
plt.boxplot(data["popularity"], vert=False)
plt.xlabel("Popularity Score")
plt.title("Boxplot of Movie Popularity")
# plt.show()

# Data Information
print(data.info())

# production companies and country i think wont be that important factor
#  revenue & runtime wont fit with recommendation (it need textual data more)
# spoken language i think it doesn't matter story does
# status wont be needed 

# tagline is textual but sometime the words used are too fancy and what movie is about can be different so (lets skip it for now)

# release date (rn i m not taking it ) but will consider it later generation wise it important
# vote average and vote count numerical column lets skip it
# movie id is similar to id


# IMPORTANT COLUMNS
""" 
    1. genre
    2. id
    3. keywords
    4. title
    5. overview
    6. cast
    7. crew
"""

data = data[['movie_id','title','overview','genres','keywords','cast','crew']]
# Cropped data
print(data.head())
print(data.info())

# saving into csv
# data.to_csv('cropped_data.csv')
# print("File sucessfully saved!!")

# new dataframe
#  3- columns (movie id, movie title, movie tags)
# movie tags will be mearged from rest columns
# cast only top 3 i will choose 
# crew only director name will be included

# Checking null values
print("Null values")
print(data.isnull().sum())
# overview has 3 values incomplete -- so dropping wont make a difference

data.dropna(inplace=True)

# Checking duplicate values
print("Duplicated Values : ")
print(data.duplicated().sum())

# lets work on genre column
print(data['genres'])
print(data.iloc[0].genres)
# its list of dict but I just need list
# ["Action","Adventure"]

# getting just list of genre
def convertFun(Obj):
    dataList = list()
    for item in ast.literal_eval(Obj):
        dataList.append(item['name'])
    return dataList

# gor genre
data['genres'] = data['genres'].apply(convertFun)
print(data['genres'])

# for keywords
data['keywords'] = data['keywords'].apply(convertFun)
print(data['keywords'])

# cast
# its too large and other data is not necessay but actor name is
# and only needs main actor 
# character seems important but is not same for each move so actor name would be enough
# and only top 3 values
print(data['cast'][0])


# getting just list of cast people
def convertCast(castObj):
    dataList = list()
    counter = 0
    for item in ast.literal_eval(castObj):
        if counter>=3:
            break
        dataList.append(item['name'])
        counter+=1
    return dataList

# for cast
data['cast'] = data['cast'].apply(convertCast)
print(data['cast'])
print(data['cast'][0])

# crew 
# print(data['crew'])
print(data['crew'][0])
# its large and unnecessay too
# only director name would be enough

def getDirector(crewObj):
    directorList = list()
    for item in ast.literal_eval(crewObj):
        # print(item)
        # print(item['job'])
        if(item['job'].lower()=='director'):
            # print(item['name'])
            directorList.append(item['name'])
            break
    return directorList

# for crew
# getDirector(data['crew'][0])
data['crew'] = data['crew'].apply(getDirector)
print(data['crew'])
print(data['crew'][0])

print(data.head())

# saving into csv
# data.to_csv('new_data.csv')
# print("File sucessfully saved!!")

# lets analyse overview
print(data['overview'])
print(data['overview'][0])
print(type(data['overview'][0]))
# textual data  so its important

# remove space with each names and genre
data['genres'] = data['genres'].apply(lambda x:[i.replace(" ","") for i in x])
data['keywords'] = data['keywords'].apply(lambda x:[i.replace(" ","") for i in x])
data['cast'] = data['cast'].apply(lambda x:[i.replace(" ","") for i in x])
data['crew'] = data['crew'].apply(lambda x:[i.replace(" ","") for i in x])

# print(data.head())
# print(data['genres'])
# print(data['keywords'])
# print(data['cast'])
# print(data['crew'])

# lets concat all the columns into tag column
data['overview'] = data['overview'].apply(lambda x:x.split())
data['tags'] = data['overview']+data['genres']+data['keywords']+data['cast']+data['crew']
print(data['tags'])

data['tags'] = data['tags'].apply(lambda x:" ".join(x))
print(data['tags'])

# create a new dataframe and saving it into csv for model training
newData = data[['movie_id','title','tags']]
newData['tags']= newData['tags'].apply(lambda x: x.lower())
print(newData)

# saving into csv
# newData.to_csv('moviesData.csv')
# print("File sucessfully saved!!")