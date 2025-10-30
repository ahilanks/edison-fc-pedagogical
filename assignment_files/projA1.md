```python
# Initialize Otter
import otter
grader = otter.Notebook("projA1.ipynb")
```

# 🏡 Project A1: Exploring Cook County Housing

## 📅 Due Date: Wednesday, July 23rd 11:59 PM PDT
You must submit this assignment to Pensieve by the on-time deadline, Wednesday, July 23rd 11:59 PM. Please read the syllabus for the Slip Day policy. No late submissions beyond what is outlined in the Slip Day policy will be accepted. We strongly encourage you to plan to submit your work to Pensieve several hours before the stated deadline. This way, you will have ample time to reach out to staff for support if you encounter difficulties with submission. While course staff is happy to help guide you with submitting your assignment ahead of the deadline, we will not respond to last-minute requests for assistance (TAs need to sleep, after all!).

Please read the instructions carefully when you are submitting your work tPensievepe.

### Collaboration Policy

Data science is a collaborative activity. While you may talk with others about the project, we ask that you **write your solutions individually**. If you discuss the assignments with others, please **include their names** below.

**Collaborators:** *list names here*

<hr style="border: 1px solid #fdb515;" />
<hr style="border: 5px solid #003262;" />
<br/><br/>

## Introduction

This project explores what can be learned from an extensive housing dataset that is embedded in a dense social context in Cook County, Illinois.

In Project A1 (this assignment), we will guide you through some basic Exploratory Data Analysis (EDA) to understand the structure of the data. Next, you will be adding a few new features to the dataset, while cleaning the data as well in the process. Lastly, you will design your own custom error metric to replace RMSE in this setting.

In Project A2 (the following assignment), you will specify and fit a linear model for the purpose of prediction. Finally, we will analyze the model's error, brainstorm ways to improve its performance, and test the custom error metric you defined in Project A1.


## 💯 Grading
Grading is broken down into auto-graded answers and free responses. For auto-graded answers, the results of your code are compared to provided and/or hidden tests. For free response, readers will evaluate how well you answered the question and/or fulfilled the requirements of the question. 

### 🎼 Score breakdown

Question | Manual | Points
----|----|----
1a | Yes | 1
1b | Yes | 1
1c | Yes | 1
1d | Yes | 1
1e | Yes | 1
2a | No | 1
2b | No | 1
3a | No | 1
3b | Yes | 1
4a | No | 2
4b | No | 1
4c | No | 2
5a | No | 1
5b | No | 2
5c | Yes | 2
6a | No | 1
6b | No | 2
6c | No | 2
6d | No | 1
7a | No | 1
7b | No | 2
8 | Yes | 2
Total | 8 | 30

## 🫵 Before You Start

For each question in the assignment, please write down your answer in the answer cell(s) right below the question. 

We understand that it is helpful to have extra cells breaking down the process towards reaching your final answer. If you happen to create new cells below your answer to run code, **NEVER** add cells between a question cell and the answer cell below it. It will cause errors when we run the autograder, and it will sometimes cause a failure to generate the PDF file.

**Important note: The local autograder tests will not be comprehensive. You can pass the automated tests in your notebook but still fail tests in the autograder.** Please be sure to check your results carefully.

### 🐛 Debugging Guide
If you run into any technical issues, we highly recommend checking out the [Data 100 Debugging Guide](https://ds100.org/debugging-guide/). In this guide, you can find general questions about Jupyter notebooks / Datahub, Pensieve, common `pandas` errors, RegEx, visualizations, and more.


```python
import numpy as np

import pandas as pd

%matplotlib inline
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")

import zipfile
import os

# Plot settings
plt.rcParams['figure.figsize'] = (12, 9)
plt.rcParams['font.size'] = 12
```

<br/><br/>
<hr style="border: 5px solid #003262;" />
<hr style="border: 1px solid #fdb515;" />

# 📊 The Data

The dataset consists of over 500,000 records from Cook County, Illinois, the county where Chicago is located. The dataset has 61 features in total; the 62nd is `Sale Price`, which you will predict with linear regression in the next part of this project. An explanation of each variable can be found in the included `codebook.txt` file (you can optionally open this by first clicking the `data` folder, then clicking `codebook.txt` file in the navigation pane). Some of the columns have been filtered out to ensure this assignment doesn't become overly long when dealing with data cleaning and formatting.

The data are split into training and test sets with 204,792 and 68,264 observations, respectively, but we will only be working on the training set for this part of the project.

Let's first extract the data from the `cook_county_data.zip`. Notice we didn't leave the `csv` files directly in the directory because they take up too much space without some prior compression. Just run the cells below to load in the initial data: 


```python
with zipfile.ZipFile('data/cook_county_data.zip') as item:
    with item.open("cook_county_train.csv") as f:
        initial_data = pd.read_csv(f, index_col='Unnamed: 0')
```

Let's load the initial data.

As a good sanity check, we should at least verify that the data shape matches the description.


```python
# 204,792 observations and 62 features in training data
assert initial_data.shape == (204792, 62)
# Sale Price is provided in the training data
assert 'Sale Price' in initial_data.columns.values
```

The next order of business is getting a feel for the variables in our data.  A more detailed description of each variable is included in `codebook.txt` (in the same directory as this notebook).  **You should take some time to familiarize yourself with the codebook before moving forward.**

Let's take a quick look at all the current columns in our initial data.


```python
initial_data.columns.values
```


```python
initial_data['Description'][0]
```

<br/><br/>
<hr style="border: 1px solid #fdb515;" />

# 🗣️ Part 1: Contextualizing the Data

Although we've already explored this dataset and its social context in Lecture 15, let's refresh our memory on the background of our dataset before diving into a full-scale analysis. 

<!-- BEGIN QUESTION -->

<br><br>

---

## 🚀 Question 1a

Based on the columns in this dataset and the values that they take, what do you think each row represents? That is, what is the granularity of this dataset? 

_Type your answer here, replacing this text._

**SOLUTION**: Each row represents one sale of a property in Cook County.

<!-- END QUESTION -->

<!-- BEGIN QUESTION -->

<br><br>

---
## 🚀 Question 1b
Why was this data collected? For what purposes? By whom?

**You should watch [Lecture 15](https://ds100.org/su25/lecture/lec15/) before attempting this question.**

**Note:** If you are completing this assignment before Lecture 15 is officially released, feel free to watch [Lecture 15](https://ds100.org/sp25/lecture/lec15/) from Spring 2025, which contains roughly the same content.

_Type your answer here, replacing this text._

**SOLUTION**: This data was collected by the CCAO specifically to predict sale price values for houses. These sale prices were utilized to assign property taxes for the county.

<!-- END QUESTION -->

<!-- BEGIN QUESTION -->

<br><br>

---
## 🚀 Question 1c

Craft at least two questions about housing in Cook County that can be answered with this dataset and provide the type of analytical tool you would use to answer it (e.g. "I would create a ___ plot of ___ and ___" or "I would calculate the ___ [summary statistic] for ___ and ____"). Be sure to reference the columns that you would use and any additional datasets you would need to answer that question.

_Type your answer here, replacing this text._

**SOLUTION**: Answers will vary with some possibilities listed below:
1. What is the average home price in Cook County over this time period? I would calculate the mean and median of the `Sale Price`.
2. Which month of the year has the highest `Sale Price`s? I would create a line plot showing the median `Sale Price` across the `Sale Month of Year`.
3. Are the sale prices near the airport lower? I would calculate the median `Sale Price` for sales subject to `O'Hare Noise` and sale not subject to it.
4. What is the history of home construction across Cook County? I would make a map of Cook County where each `Neighborhood` has a color shaded based on the average age of construction. This would require a separate data set.


<!-- END QUESTION -->

<!-- BEGIN QUESTION -->

<br><br>

---
## 🚀 Question 1d

Suppose now, in addition to the information already contained in the dataset, you also have access to several new columns containing demographic data about the owner, including race/ethnicity, gender, age, annual income, and occupation. Provide one new question about housing in Cook County that can be answered using at least one column of demographic data and at least one column of existing data and provide the type of analytical tool you would use to answer it.

_Type your answer here, replacing this text._

**SOLUTION**: Answers will vary with some possibilities listed below:
1. Does race have an effect on sale prices? I would create a bar chart showing the median and/or mean `Sale Price` grouped by race/ethnicity.
2. Do people with higher annual incomes own larger or more expensive houses? I would create a scatter plot showing annual income on the x-axis and the `Sale Price` (or `Building Square Feet`) on the y-axis
3. Is the race/ethnicity of Cook County uniform throughout the county? I would make a map of Cook County where the colors are shaded based on the homeowner's race.

<!-- END QUESTION -->

<!-- BEGIN QUESTION -->

<br><br>

---
## 🚀 Question 1e

Look at `codebook.txt` to see some of the unique regional features CCAO utilizes, such as `O’Hare Noise`. Now imagine you were in charge of predicting the `Sale Price` of houses in **your hometown** (your actual real life hometown/city - not the data provided). Propose a feature that you would want to collect specific to your location and hypothesize why it might be useful in predicting the sale price of houses.

_Type your answer here, replacing this text._

SOLUTION: We are looking for thoughtful responses. For full credit, students should 1) propose a feature not present in `codebook.txt` that somehow relates to a chosen location and 2) provide a hypothesis/guess as to why that specific feature might be useful.

<!-- END QUESTION -->

<br/><br/>
<hr style="border: 1px solid #fdb515;" />

# 🤔 Part 2: Exploratory Data Analysis

This dataset was collected by the [Cook County Assessor's Office](https://datacatalog.cookcountyil.gov/Property-Taxation/Archive-Cook-County-Assessor-s-Residential-Sales-D/5pge-nu6u) in order to build a model to predict the monetary value of a home. You can read more about data collection in the CCAO’s [Residential Data Integrity Preliminary Report](https://gitlab.com/ccao-data-science---modeling/ccao_sf_cama_dev/-/blob/master/documentation/Preliminary%20Report%20on%20Data%20Integrity%20June%207,%202019.pdf). In Project A2, you will be building a linear regression model that predicts sales prices using training data, but it's important to first understand how the structure of the data informs such a model. In this section, we will make a series of exploratory visualizations and feature engineering in preparation for that prediction task.

Note that we will perform EDA on the **initial data**.

### 🔖 Sale Price
We begin by examining the distribution of our target variable `Sale Price`. We have provided the following helper method `plot_distribution` that you can use to visualize the distribution of the `Sale Price` using both the histogram and the box plot at the same time. Run the following 2 cells.


```python
def plot_distribution(data, label):
    fig, axs = plt.subplots(nrows=2)

    sns.distplot(
        data[label], 
        ax=axs[0]
    )
    sns.boxplot(
        x=data[label],
        width=0.3, 
        ax=axs[1],
        showfliers=False,
    )

    # Align axes
    spacer = np.max(data[label]) * 0.05
    xmin = np.min(data[label]) - spacer
    xmax = np.max(data[label]) + spacer
    axs[0].set_xlim((xmin, xmax))
    axs[1].set_xlim((xmin, xmax))

    # Remove some axis text
    axs[0].xaxis.set_visible(False)
    axs[0].yaxis.set_visible(False)
    axs[1].yaxis.set_visible(False)

    # Put the two plots together
    plt.subplots_adjust(hspace=0)
    fig.suptitle("Distribution of " + label)
```


```python
plot_distribution(initial_data, label='Sale Price')
```

We can see that the data is highly skewed to the right currently, probably because of some extremely expensive houses. To get a clearer view of the distribution, run the following cell to examine a more limited range of house prices from [\\$0, \\$1,000,000]. 


```python
no_right_outliers = initial_data[initial_data['Sale Price'] <= 1000000]['Sale Price']
plt.hist(no_right_outliers, bins=200)
plt.xlabel("Sale Price")
plt.ylabel("Count")
plt.title("Distribution of Sale Price")
plt.show()
```

Interestingly, we also see this spike near in the smallest bin of our `Sale Price` distribution, something that wasn't immediately evident from our initial plot. Run the following cell to see which values are the most common.


```python
initial_data['Sale Price'].value_counts()
```

This should be immediately concerning. While we don't know the exact reason why so many houses were reported as \\$1 (most likely a placeholder value of some sort), including these data points in any model would heavily skew the fit. After all, most houses are worth more than \\$1!

<br><br>

---
## 🚀 Question 2a

Our findings with the \\$1 entries indicates something interesting may be happening with small valued `Sale Price`s. In the cell below, use `value_counts()` to assess the count of entries for `Sale Prices` in the range of [\\$0, \\$500). Then assign `q2a` to a **list** of the **top 4 most** common `Sale Price`s as integers within the range of [\\$0, \\$500) in descending order of counts.


```python
print(initial_data[initial_data['Sale Price'] < 500]['Sale Price'].value_counts()[:4]) # SOLUTION
q2a = [1, 100, 10, 101] # SOLUTION
```


```python
grader.check("q2a")
```

This exploration has indicated to us that moving forward we should probably pick a cutoff to get rid of smaller, probably unrepresentative `Sale Price`s. As a result, moving forward you will be asked to only look at households whose price is at least \\$500 dollars. While this cutoff is slightly arbitrary, this decision was made to address these unrealistically low values. 

On the other hand, there are also the upper-bound outliers that skewed our data in the first place. Run the cell below to find the proportion of how many buildings sold for over \\$1,000,000.


```python
len(initial_data[initial_data['Sale Price'] > 1000000]) / len(initial_data[initial_data['Sale Price'] >= 500])
```

Since there's only around 3% (or 5,000) buildings that have sold over \\$1,000,000 it would definitely be reasonable to build a model for the [\\$500, \\$1,000,000] range. For ProjA1 though, we're going to try and build a model to handle the entire range from [\\$500, infinity). As a result, we will need to reason with how the outliers shape the distribution of points. One way we can make our initial visualization more legible is by log-transforming our data to neutralize the impact of the right outliers.

<br><br>

---
## 🚀 Question 2b

As previously established to zoom in on the visualization of most households, we will focus only on a subset of `Sale Price` for this assignment. In addition, it may be a good idea to apply a log transformation to `Sale Price`. In the cell below, assign `training_data` to a new `DataFrame` that is the same as `initial_data` **except with the following changes**:

- `training_data` should contain only households whose price is at least $500.
- `training_data` should contain a new `Log Sale Price` column that contains the log-transformed sale prices.

**You should NOT remove or modify the original column `Sale Price` as it will be helpful for later questions.** If you accidentally remove it, just restart your kernel and run the cells again.

**Note**: This also implies from now on, our target variable in the model will be the log-transformed sale prices from the column `Log Sale Price`. 

*To ensure that any error from this part does not propagate to later questions, there will be no hidden tests for this question.*


```python
# BEGIN SOLUTION
training_data = initial_data[initial_data['Sale Price'] >= 500]
training_data['Log Sale Price'] = np.log(training_data['Sale Price'])
# END SOLUTION
```


```python
grader.check("q2b")
```

Let's create a new distribution plot using the log-transformed sale prices. As a sanity check, you should see that the distribution for `Log Scale Price` is much more uniform.


```python
plot_distribution(training_data, label='Log Sale Price');
```

<br><br>

---
## 🚀 Question 3a

Next, we want to explore if there is any correlation between `Log Sale Price` and the total area occupied by the property. The `codebook.txt` file tells us the column `Building Square Feet` should do the trick — it measures "(from the exterior) the total area, in square feet, occupied by the building".

Let's also apply a log transformation to the `Building Square Feet` column.

In the following cell, create a new column `Log Building Square Feet` in our `training_data` that contains the log-transformed area occupied by each property. 

**You should NOT remove or modify the original `Building Square Feet` column as it will be used for later questions**. If you accidentally remove it, just restart your kernel and run the cells again.

*To ensure that any errors from this part do not propagate to later questions, there will be no hidden tests for this question.*


```python
training_data['Log Building Square Feet'] = np.log(training_data['Building Square Feet']) # SOLUTION
```


```python
grader.check("q3a")
```

<!-- BEGIN QUESTION -->

<br><br>

---
## 🚀 Question 3b

In the visualization below, we created a `jointplot` with `Log Building Square Feet` on the x-axis, and `Log Sale Price` on the y-axis. In addition, we fit a simple linear regression line through the bivariate scatter plot in the middle.

Based on the following plot, would `Log Building Square Feet` make a good candidate as one of the features for our model? Why or why not?

**Hint:** To help answer this question, ask yourself: what kind of relationship does a “good” feature share with the target variable we aim to predict?

![Joint Plot](images/q2p3_jointplot.png)


_Type your answer here, replacing this text._

**SOLUTION**: There seems to be a pretty strong correlation between `Log Sale Price` and `Log Building Square Feet`. Since they appear to be strongly associated, `Log Building Square Feet` does make a great candidate as one of the key features for our model.

<!-- END QUESTION -->

<br><br>

---
## 🚀 Question 4a

Continuing from the previous part, as you explore the dataset, you might still run into more outliers that prevent you from creating a clear visualization or capturing the trend of the majority of the houses. 

Write a function `remove_outliers` that removes outliers from the dataset based on a threshold value of a variable. For example, `remove_outliers(training_data, 'Building Square Feet', lower=500, upper=8000)` should return a copy of `data` with only observations that satisfy `Building Square Feet` less than 8000 (exclusive) and `Building Square Feet` greater than 500 (exclusive).

**Note:** The provided tests simply check that the `remove_outliers` function you defined does not mutate the input data in-place. They do not check that you have implemented `remove_outliers` correctly so that it works with any data, variable, lower, and upper bound.


```python
def remove_outliers(data, variable, lower=-np.inf, upper=np.inf):
    """
    Input:
      data (DataFrame): the table to be filtered
      variable (string): the column with numerical outliers
      lower (numeric): observations with values lower than or equal to this will be removed
      upper (numeric): observations with values higher than or equal to this will be removed
    
    Output:
      a DataFrame with outliers removed
      
    Note: This function should not change mutate the contents of data.
    """  
    # BEGIN SOLUTION
    return data[(data[variable] < upper) & (data[variable] > lower)]
    
    # ALTERNATE SOLUTION
    # return data.loc[(data[variable] > lower) & (data[variable] < upper), :]
    # END SOLUTION
```


```python
grader.check("q4a")
```

<br><br>

---
## 🚀 Question 4b

To give an example on how `remove_outliers` might be useful in the future, plot the distribution of the attribute `Estimate (Land)` below using `plot_distribution` with the provided code below. From `codebook.txt`, `Estimate (Land)` estimates the market value of a property’s land from the prior tax year. 

Indicate if the following statement is correct. Assign your answer to `q4bstatement`. 

“At least 95% of the properties in `training_data` have `Estimate (Land)` values less than $500,000.00”


```python
# Run this to see the distribution!
plot_distribution(training_data, label='Estimate (Land)');
```


```python
# This should be set to True or False
q4bstatement = True # SOLUTION
```


```python
grader.check("q4b")
```

<br><br>

---
## 🚀 Question 4c

Similar to the exploration of `Sale Price` in Question 2, you may have observed that `Estimate (Land)` contains some points that heavily skew its distribution. One way to address these issues is to transform the data to a different scale, as we did with `Sale Price`. Another way is to remove outliers. 

In this subpart, we define an outlier as any point that is 1.5 interquartile ranges above Q3 or below Q1 (exclusive of the boundary). Assign `IQR` to the interquartile range of `Estimate (Land)`. Then, assign `q4c_training_data` to `training_data` with only rows which are not considered `Estimate (Land)` outliers using `remove_outliers`.

If you need a refresher on how the IQR works, you can read this [Wikipedia page](https://en.wikipedia.org/wiki/Interquartile_range).

**Hint:** The `pandas` function `quantile` [documentation](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.quantile.html) will be useful in calculating the IQR and outliers. 


```python
IQR = training_data['Estimate (Land)'].quantile(0.75) - training_data['Estimate (Land)'].quantile(0.25) # SOLUTION

# BEGIN SOLUTION 
upper_boundary = training_data['Estimate (Land)'].quantile(0.75) + (IQR * 1.5) 
lower_boundary = training_data['Estimate (Land)'].quantile(0.25) - (IQR * 1.5) 
# END SOLUTION

q4c_training_data = remove_outliers(training_data, "Estimate (Land)", lower = lower_boundary, upper = upper_boundary) # SOLUTION 
```


```python
grader.check("q4c")
```

Let's create a new distribution plot using the `Estimate (Land)` with outliers removed. As a sanity check for Question 4c, you should see that the distribution for `Estimate (Land)` is much less skewed with `q4c_training_data`!


```python
plot_distribution(q4c_training_data, label='Estimate (Land)');
```

<br/><br/>
<hr style="border: 1px solid #fdb515;" />

# ⛲ Part 3: Feature Engineering

In this section, we will walk you through a few feature engineering techniques. 

### 🚽 Bathrooms

Let's start simple by extracting the total number of bathrooms as our first feature for the model. You may notice that the `Bathrooms` column doesn't actually exist in the original `DataFrame`! Instead, it is part of the `Description` column.

<br><br>

---
## 🚀 Question 5a

Let's take a closer look at the `Description` column first. Compare the description for a few rows. For the following list of variables, how many of them can be extracted from the `Description` column? Assign your answer to a list of integers corresponding to the statements that you think are true (ie. `[1, 2, 3]`).

1. The date the property was sold on.
2. The number of stories the property contains.
3. The previous owner of the property.
4. The address of the property.
5. The number of garages the property has.
6. The total number of rooms inside the property.
7. The total number of bedrooms inside the property.
8. The total number of bathrooms inside the property.


```python
# optional cell for scratch work 
```


```python
q5a = [1, 2, 4, 6, 7, 8] # SOLUTION
```


```python
grader.check("q5a")
```


```python
# optional cell for scratch work
```

<br><br>

---
## 🚀 Question 5b

Write a function `add_number_bathrooms(data)` that returns a copy of `data` with an additional column called `Bathrooms` that contains the total number of bathrooms (**as floats**) for each house. Treat missing values as zeros, if necessary. Remember that you can make use of vectorized code here; you shouldn't need any `for` statements. 

**Hint**: You should consider inspecting the `Description` column to figure out if there is any general structure within the text. Once you have noticed a certain pattern, you are set with the power of RegEx!


```python
def add_total_bathrooms(data):
    """
    Input:
      data (DataFrame): a DataFrame containing at least the Description column.

    Output:
      a Dataframe with a new column "Bathrooms" containing floats.

    """
    with_rooms = data.copy()
    # BEGIN SOLUTION
    rooms_regex = r'([\d\.]+) of which are bathrooms'
    rooms = with_rooms['Description'].str.extract(rooms_regex).astype(float)
    with_rooms['Bathrooms'] = rooms
    # END SOLUTION
    return with_rooms

training_data = add_total_bathrooms(training_data)
```


```python
grader.check("q5b")
```

<!-- BEGIN QUESTION -->

<br><br>

---
## 🚀 Question 5c

Create a visualization that clearly and succinctly shows if there exists an association between  `Bathrooms` and `Log Sale Price`. A good visualization should satisfy the following requirements:
- It should avoid overplotting.
- It should have clearly labeled axes and a succinct title.
- It should convey the strength of the correlation between `Sale Price` and the number of rooms: in other words, you should be able to look at the plot and describe the general relationship between `Log Sale Price` and `Bathrooms`.

**Hint**: A direct scatter plot of the `Sale Price` against the number of rooms for all of the households in our training data might risk overplotting.


```python
# BEGIN SOLUTION
sns.boxplot(x='Bathrooms', y='Log Sale Price', data=training_data, whis=5, color="orange");
plt.title('Log Sale Price distribution for each value of Bathroom');
# END SOLUTION
```

<!-- END QUESTION -->

Now, let's take a look at the relationship between neighborhood and sale prices of the houses in our dataset.
Notice that currently we don't have the actual names for the neighborhoods. Instead we will use a similar column, `Neighborhood Code` (which is a numerical encoding of the actual neighborhoods by the Assessment office).

<br><br>

---
## 🚀 Question 6a

Before creating any visualization, let's quickly inspect how many different neighborhoods we are dealing with.

Assign the variable `num_neighborhoods` to the total number of unique neighborhoods in `training_data`. 



```python
num_neighborhoods = len(training_data['Neighborhood Code'].unique()) # SOLUTION
num_neighborhoods
```


```python
grader.check("q6a")
```

<br><br>

---
## 🚀 Question 6b

If we try directly plotting the distribution of `Log Sale Price` for all of the households in each neighborhood using the `plot_categorical` function from the next cell, we get the following visualization.


![overplot](images/q5p2_catplot.png)



```python
# Feel free to create a cell below this and run plot_categorical(training_data) if you want to see what this function outputs.
def plot_categorical(neighborhoods):
    fig, axs = plt.subplots(nrows=2)

    sns.boxplot(
        x='Neighborhood Code',
        y='Log Sale Price',
        data=neighborhoods,
        ax=axs[0],
    )

    sns.countplot(
        x='Neighborhood Code',
        data=neighborhoods,
        ax=axs[1],
    )

    # Draw median price
    axs[0].axhline(
        y=training_data['Log Sale Price'].median(), 
        color='red',
        linestyle='dotted'
    )

    # Label the bars with counts
    for patch in axs[1].patches:
        x = patch.get_bbox().get_points()[:, 0]
        y = patch.get_bbox().get_points()[1, 1]
        axs[1].annotate(f'{int(y)}', (x.mean(), y), ha='center', va='bottom')

    # Format x-axes
    axs[1].set_xticklabels(axs[1].xaxis.get_majorticklabels(), rotation=90)
    axs[0].xaxis.set_visible(False)

    # Narrow the gap between the plots
    plt.subplots_adjust(hspace=0.01)
```

Oh no, looks like we have run into the problem of overplotting again! 

You might have noticed that the graph is overplotted because **there are actually quite a few neighborhoods in our dataset**! For the clarity of our visualization, we will have to zoom in again on a few of them. The reason for this is our visualization will become quite cluttered with a super dense x-axis.

Assign the variable `in_top_10_neighborhoods` to a copy of `training_data` that has been filtered to only contain rows corresponding to properties that are in one of the top 10 most popular neighborhoods. We define the top 10 most popular neighborhoods as being the 10 neighborhood codes that have the greatest number of property sales within them.


```python
top_10_neighborhood_codes = training_data['Neighborhood Code'].value_counts().head(10).index.tolist() # SOLUTION 
in_top_10_neighborhoods = training_data[training_data['Neighborhood Code'].isin(top_10_neighborhood_codes)] # SOLUTION 
```


```python
grader.check("q6b")
```

Let's create another of the distribution of sale price within in each neighborhood again, but this time with a narrower focus!


```python
plot_categorical(neighborhoods=in_top_10_neighborhoods)
```

<br><br>

---
## 🚀 Question 6c

From the plot above, we can see that there is much less data available for some neighborhoods. For example, Neighborhood 71 has only around 27% of the number of datapoints as Neighborhood 30.

One way we can deal with the lack of data from some neighborhoods is to create a new feature that bins neighborhoods together. We’ll categorize our neighborhoods in a crude way. In this question, we’ll compute how “expensive” each neighborhood is by aggregating the `Log Sale Price`s for all properties in a particular neighborhood using a `metric`, such as the median. We’ll use this `metric` to find the top `n` most expensive neighborhoods. Then, in `q6d`, we’ll label these “expensive neighborhoods” and leave all other neighborhoods unmarked.

Fill in `find_expensive_neighborhoods` to return a **list** of the neighborhood codes of the **top `n`** most expensive neighborhoods as measured by our choice of aggregating function, `metric`.

For example, calling `find_expensive_neighborhoods(training_data, n=3, metric=np.median)` should return the 3 neighborhood codes with the highest median `Log Sale Price` computed across all properties in those neighborhood codes. 


```python
def find_expensive_neighborhoods(data, n=3, metric=np.median):
    """
    Input:
      data (DataFrame): should contain at least an int-valued 'Neighborhood Code'
        and a numeric 'Log Sale Price' column
      n (int): the number of top values desired
      metric (function): function used for aggregating the data in each neighborhood.
        for example, np.median for median prices
    
    Output:
      a list of the the neighborhood codes of the top n highest-priced neighborhoods 
      as measured by the metric function
    """
    neighborhoods = ...
    # BEGIN SOLUTION NO PROMPT
    # Credit: Yash
    neighborhoods = (data
                     .groupby('Neighborhood Code')
                     .agg({'Sale Price' : metric})
                     .sort_values('Sale Price', ascending = False)
                     .index[:n]
                     .tolist())
    
    # Alternative solution 
    neighborhoods = list(
        data
        .groupby('Neighborhood Code')['Log Sale Price']
        .agg(metric)
        .sort_values(ascending=False)
        .head(n)
        .index.values
    )
    
    # END SOLUTION
    
    # This makes sure the final list contains the generic int type used in Python3, not specific ones used in NumPy.
    return [int(code) for code in neighborhoods]

expensive_neighborhoods = find_expensive_neighborhoods(training_data, 3, np.median)
expensive_neighborhoods
```


```python
grader.check("q6c")
```

<br><br>

---
## 🚀 Question 6d

We now have a list of neighborhoods we've deemed as higher-priced than others.  Let's use that information to write an additional function `add_in_expensive_neighborhood` that takes in a `DataFrame` of housing data (`data`) and a list of neighborhood codes considered to be expensive (`expensive_neighborhoods`). You can think of `expensive_neighborhoods` as being the output of the function `find_expensive_neighborhoods` from `q6c`. 

Using these inputs, `add_in_expensive_neighborhood` should add a column to `data` named `in_expensive_neighborhood` that takes on the **integer** value of 1 if a property is part of a neighborhood in `expensive_neighborhoods` and the integer value of 0 if it is not. This type of variable is known as an **indicator variable**.

**Hint:** `pd.Series.astype` [(documentation)](https://pandas.pydata.org/docs/reference/api/pandas.Series.astype.html) may be useful for converting `True`/`False` values to integers.


```python
def add_in_expensive_neighborhood(data, expensive_neighborhoods):
    """
    Input:
      data (DataFrame): a DataFrame containing a 'Neighborhood Code' column with values
        found in the codebook
      expensive_neighborhoods (list of ints): ints should be the neighborhood codes of
        neighborhoods pre-identified as expensive
    Output:
      DataFrame identical to the input with the addition of a binary
      in_expensive_neighborhood column
    """
    data['in_expensive_neighborhood'] = ...
    data['in_expensive_neighborhood'] = data['Neighborhood Code'].isin(expensive_neighborhoods).astype('int32') # SOLUTION NO PROMPT
    return data

expensive_neighborhoods = find_expensive_neighborhoods(training_data, 3, np.median)
training_data = add_in_expensive_neighborhood(training_data, expensive_neighborhoods)
```


```python
grader.check("q6d")
```

In the following question, we will take a closer look at the `Wall Material` feature of the dataset and examine how we can incorporate categorical features into our linear model.

<br><br>

---
## 🚀 Question 7a

If we look at `codebook.txt` carefully, we can see that the Assessor's Office uses the following mapping for the numerical values in the `Wall Material` column.
```
Other Heating (Nominal): 

       1    Wood
       2    Masonry
       3    Wood&Masonry
       4    Stucco

```

Write a function `substitute_wall_material` that replaces each numerical value in `Wall Material` with their corresponding heating source. Your function should return a new `DataFrame`, not modify the existing `DataFrame`. If you modify the existing `DataFrame` by accident, you can load `training_data` again in `q2b`.

**Hint**: the `DataFrame.replace` ([documentation](https://pandas.pydata.org/pandas-docs/stable/generated/pandas.DataFrame.replace.html)) method may be useful here.


```python
def substitute_wall_material(data):
    """
    Input:
      data (DataFrame): a DataFrame containing a 'Wall Material' column.  Its values
                         should be limited to those found in the codebook
    Output:
      new DataFrame identical to the input except with a refactored 'Wall Material' column
    """
    # BEGIN SOLUTION
    replacements = {
        'Wall Material': {
            1: 'Wood',
            2: 'Masonry',
            3: 'Wood&Masonry',
            4: 'Stucco'
        }
    }
    
    new_data = data.replace(replacements)
    # END SOLUTION
    return new_data
    
training_data_mapped = substitute_wall_material(training_data)
training_data_mapped.head()
```


```python
grader.check("q7a")
```

<br><br>

---
## 🚀 Question 7b

#### An Important Note on One-Hot-Encoding 

Unfortunately, simply replacing the integers with the appropriate strings isn’t sufficient for using `Wall Material` in our model.  Since `Wall Material` is a categorical variable, we will have to one-hot-encode the data. For more information on why we want to use one-hot-encoding, refer to this [link](https://machinelearningmastery.com/why-one-hot-encode-data-in-machine-learning/).

Complete the following function `ohe_wall_material` that returns a `DataFrame` with the new column one-hot-encoded on the wall material of the household. These new columns should have the form `Wall Material_MATERIAL`. Your function should return a new `DataFrame` and **should not modify the existing `DataFrame`**.

You should use `scikit-learn`’s `OneHotEncoder` to perform the one-hot-encoding. `OneHotEncoder` will automatically generate column names of the form `Wall Material_MATERIAL`. Refer back to the video walkthrough for Question 1 of Lab 7 for an example of its use. Unlike in the lab example however, in this problem we only wish to construct the one-hot-encoding columns **without removing any columns**.


```python
from sklearn.preprocessing import OneHotEncoder

def ohe_wall_material(data):
    """
    One-hot-encodes wall material. New columns are of the form "Wall Material_MATERIAL".
    """
    ...
    # BEGIN SOLUTION NO PROMPT
    oh_enc = OneHotEncoder()
    oh_enc.fit(data[['Wall Material']])
    oh_enc_columns = pd.DataFrame(oh_enc.transform(data[['Wall Material']]).toarray(), # .todense() also works
                           columns=oh_enc.get_feature_names_out(),
                           index = data.index)
    
    return data.merge(oh_enc_columns, left_index=True, right_index=True)
    # return data.join(oh_enc_columns) # joining hasn't been covered yet 
    # END SOLUTION

training_data_ohe = ohe_wall_material(training_data_mapped)
# This line of code will display only the one-hot-encoded columns in training_data_ohe that 
# have names that begin with “Wall Material_" 
training_data_ohe.filter(regex='^Wall Material_').head(10)
```


```python
grader.check("q7b")
```

Lastly, to give us a warm-up for Project A2, we will be discussing error metrics and designing our own custom error metric.

<!-- BEGIN QUESTION -->

<br><br>

---
## 🚀 Question 8

As mentioned in Lecture 15, RMSE—a very powerful error metric as seen in previous lectures—is not the best choice when evaluating the *fairness* of a property appraisal system and can be quite limiting. In short, it doesn't tell you:

1. The distribution of the errors  
2. The sign (+/-) of the errors  
3. The relative size of the errors  

These aspects can be crucial when we are performing data analysis and developing a predictive model ourselves in this project. To address this, we will design our own custom error metric that may outperform RMSE in these areas and help us build a better machine learning model. In fact, you will apply this custom error metric in Project A2 and compare it against RMSE.

In the following cell (feel free to use $\LaTeX$ in combination with Markdown syntax), define a custom error metric that you believe would better capture fairness concerns in housing price prediction. Your should:

1. **Define a mathematical formula** for your custom error metric that penalizes unfair predictions
2. **Explain your reasoning** for why you think this metric captures fairness better than standard metrics like MSE or MAE

**Hint:** If you are completely lost, you might consider metrics that weight errors differently based on property characteristics, or that penalize systematic biases across different groups.

**Note:** This is a relatively open question, and there is no single best answer. Feel free to search online to see how other models have defined their custom error metrics. However, **DO NOT** copy their ideas—use them only as inspiration.

_Type your answer here, replacing this text._

**SOLUTION:** This is a very open quesiton. Error metrics that student propose could include but are not limited to the following:

1. Weighted Absolute Error

Assign higher penalty to errors on expensive houses (e.g., by weighting absolute error by the true price).

$$
\text{WeightedAbsError} = \frac{1}{n} \sum_{i=1}^n |y_i - \hat{y}_i| \times w_i, \quad w_i = \frac{y_i}{\bar{y}}
$$

2. Error with Floor/Ceiling Penalty

If we want to penalize underestimation or overestimation more strongly, define asymmetric penalties:

$$
\text{FloorCeilPen} = \frac{1}{n} \sum_{i=1}^n
\begin{cases}
\alpha \cdot |y_i - \hat{y}_i| & \text{if } \hat{y}_i < y_i \\
\beta \cdot |y_i - \hat{y}_i| & \text{if } \hat{y}_i \geq y_i
\end{cases}
$$

3. Log-Transformed RMSE

Apply RMSE on the logarithm of prices to reduce skew and better measure relative error:

$$
\text{LogRMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^n (\log(y_i + 1) - \log(\hat{y}_i + 1))^2}
$$

As long as students are presenting the mathematical formula and explaining why they think it would be a better error metric than RMSE (it does not have to be correct, since they will address this in the second part of Project A), they can be awarded full points.

<!-- END QUESTION -->

<br/><br/>
<hr style="border: 5px solid #003262;" />
<hr style="border: 1px solid #fdb515;" />

## Robin congratulates you for finishing Project A1!

<center>
<img src = "images/robin.png" width = "270"> 

What's next? In Project A2, you will focus on building a linear regression model to predict house prices. You will be well-prepared to build such a model: you have considered what is in this dataset, what it can be used for, and engineered some features that should be useful for prediction. As we look into creating a house-pricing model for Cook County, we'll also consider some challenging social implications touched on in Lecture 15 that this model may carry. 

### Course Content Feedback

If you have any feedback about this assignment or about any of our other weekly, weekly assignments, lectures, or discussions, please fill out the [Course Content Feedback Form](https://forms.gle/HojqxhVEzcN4PDTm8). Your input is valuable in helping us improve the quality and relevance of our content to better meet your needs and expectations!

### Submission Instructions

Below, you will see a cell. Running this cell will automatically generate a zip file with your autograded answers. Once you submit this file to the Project A1 Coding assignment on Pensieve, Pensieve will automatically submit a PDF file with your written answers to the Project A1 Written assignment. If you run into any issues when running this cell, feel free to check this [section](https://ds100.org/debugging-guide/autograder_gradescope/autograder_gradescope.html#why-does-grader.exportrun_teststrue-fail-if-all-previous-tests-passed) in the Data 100 Debugging Guide.

If there are issues with automatically generating the PDF, you can try downloading the notebook as a PDF by clicking on `File -> Save and Export Notebook As... -> PDF`. If that doesn't work either, you can manually take screenshots of your answers to the manually graded questions and submit those. 

**You are responsible for ensuring your submission follows our requirements, that the PDF for Proj A1 written answers was generated/submitted correctly, and that the file was submitted to the correct assignment. We will not be granting regrade requests nor extensions to submissions that don't follow instructions.** If you encounter any difficulties with submission, please don't hesitate to reach out to staff prior to the deadline. 

## Submission

Make sure you have run all cells in your notebook in order before running the cell below, so that all images/graphs appear in the output. The cell below will generate a zip file for you to submit. **Please save before exporting!**


```python
# Save your notebook first, then run this cell to export your submission.
grader.export(run_tests=True)
```

 
