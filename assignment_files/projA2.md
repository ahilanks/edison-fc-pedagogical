```python
# Initialize Otter
import otter
grader = otter.Notebook("projA2.ipynb")
```

# 🏘️ Project A2: Predicting Housing Prices in Cook County

## Due Date: Friday, July 25th 11:59 PM PDT
You must submit this assignment to Pensieve by the on-time deadline, Friday, July 25th, 11:59 PM. Please read the syllabus for the Slip Day policy. No late submissions beyond what is outlined in the Slip Day policy will be accepted. We strongly encourage you to plan to submit your work to Pensieve several hours before the stated deadline. This way, you will have ample time to reach out to staff for support if you encounter difficulties with submission. While course staff is happy to help guide you with submitting your assignment ahead of the deadline, we will not respond to last-minute requests for assistance (TAs need to sleep, after all!).

Please read the instructions carefully when you are submitting your work to Pensieve.


### Collaboration Policy

Data science is a collaborative activity. While you may talk with others about the project, we ask that you **write your solutions individually**. If you discuss the assignments with others, please **include their names** below.

**Collaborators:** *list names here*

<br/><br/>
<hr style="border: 5px solid #003262;" />
<hr style="border: 1px solid #fdb515;" />

## 📝 Mid-Semester Survey

Please fill out the anonymous mid-semester survey. You can find the link [here](https://docs.google.com/forms/d/1-sTEeWhsPl956jJR3g0fxjrDVFqL0-B3odP34fqp2Ps/viewform?edit_requested=true). We appreciate your feedback!

At the end of the survey, you'll receive a password. Assign `qsurvey` to the password to receive credit for completing the survey.

Note: The public test only checks if you enter the password in the correct format; it does not check if the password is correct.


```python
qsurvey = "GoBears" # SOLUTION
```


```python
grader.check("qsurvey")
```

## Introduction

In Project A1, you performed some basic Exploratory Data Analysis (EDA), laying out the thought process that leads to certain modeling decisions. Then, you added a few new features to the dataset and cleaned the data.

In this project, we will specify and fit a linear model to a few features of the housing data to predict home prices. Then, we will analyze the error of the model and brainstorm ways to improve the model's performance. Finally, we'll think about the implications of predictive modeling within the Cook County Assessor's Office (CCAO) case study. This is especially relevant because statistical modeling is how the CCAO valuates properties. 

Given the history of racial discrimination in housing policy and property taxation in Cook County, consider the impacts of your modeling results as you work through this project, and think about what fairness might mean to property owners in Cook County.

After this part of the project, you should be comfortable with:
- Implementing a data processing pipeline using `pandas`.
- Using `scikit-learn` to build and fit linear models.

## Score Breakdown

Question | Manual | Points
----|----|----
survey| No | 1
1a | Yes | 1
1b | Yes | 1
1c | No | 1
1d | Yes | 1
1e | Yes | 1
2 | No | 2
3a | No | 2
3b | No | 3
3c | No | 2
4a | Yes | 2
4b | No | 1
4ci | No | 1
4cii | No | 1
5a | No | 0
5b | No | 0
5c | No | 0
5d | No | 3
5e | No | 0
5f | No | 0
5g | No | 0
6a | No | 1
6b | No | 2
6c | Yes | 2
7a | Yes | 1
7b | Yes | 2
8a | Yes | 2
8b | No | 0
Test Prediction | No | 3
Total | 9 | 36

## Before You Start

For each question in the assignment, please write down your answer in the answer cell(s) right below the question. 

We understand that it is helpful to have extra cells breaking down the process towards reaching your final answer. If you happen to create new cells below your answer to run code, **NEVER** add cells between a question cell and the answer cell below it. It will cause errors when we run the autograder, and it will sometimes cause a failure to generate the PDF file.

**Important note: The local autograder tests will not be comprehensive. You can pass the automated tests in your notebook but still fail tests in the autograder.** Please be sure to check your results carefully.

### Debugging Guide
If you run into any technical issues, we highly recommend checking out the [Data 100 Debugging Guide](https://ds100.org/debugging-guide/). In this guide, you can find general questions about Jupyter notebooks / Datahub, Pensieve, common `pandas` errors, RegEx, visualizations, and Proj. A1 and A2 common questions.


```python
import numpy as np

import pandas as pd
from pandas.api.types import CategoricalDtype

%matplotlib inline
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import linear_model as lm

import warnings
warnings.filterwarnings("ignore")

import zipfile
import os

from ds100_utils import *
from feature_func import *

# Plot settings
plt.rcParams['figure.figsize'] = (12, 9)
plt.rcParams['font.size'] = 12
```

Let's load the training, validation, and test data.


```python
with zipfile.ZipFile('cook_county_data.zip') as item:
    item.extractall()
```

The dataset is split into a training set, a validation set, and a test set. In this project, you will train and validate a model using the training and validation sets, and then use a model trained on the combined training and validation sets to predict the **logarithm (log)** of `Sale Price`s of the test set.

-   Importantly, the test set we provide to you does not contain the values of our target variable, **log**(`Sale Price`). You can only use this test set to generate predictions.

In the cell below, we load the training and validation sets into the `DataFrame` `training_val_data` and the test set into the `DataFrame` `test_data`.

> If you are wondering why we are predicting log(sale price) instead of the sale price itself: In Project A1, we added the `Log Sale Price` column, which is the logarithm of the sale price column, to neutralize the impact of extreme right-skewed outliers on the fitted model. A natural but misguided extension: Train the model to predict the log sale price, exponentiate the predictions to return to dollar units, and then evaluate on dollar units.
>
> However, even if your model fits well by accurately predicting the log sale price, that does **not** necessarily mean it will perform well after exponentiating the prediction back to actual sale price. Here's a simple example to illustrate this:
>
> Let’s say the dataset of actual sale prices is { $e^0 = \$1$, $e^{10} \approx \$22,000$ }. In other words, we have one home worth $\$1$, and another home worth $\$22,000$.
>
> Suppose we train a constant model on log prices using MSE. The log prices are { $\log(e^0) = 0$, $\log(e^{10}) = 10$}.
>
> The model that would best predict the log prices {0, 10} will always output a log sale price of 5 (i.e., the average of 0 and 10). In other words, the model will always output a raw price of $e^5 \approx \$148$.
>
> Even though this model has minimized error on **log** prices, it has not minimized error on **actual** prices. If we predict $\$148$, we have a huge error on the home worth $\$22,000$!
>
> If we wanted to minimize error on actual prices, we should train the model on actual prices. If we were to train a constant model on actual prices, it would always predict $\frac{1+22000}{2} \approx 11000$. Indeed, $(1-11000)^2+(22000-11000)^2 \ll (1-148)^2+(22000-148)^2$.
>
> For the sake of accurately evaluating your model, we will be testing your predictions against the **log** of sale prices, rather than exponentiating them and comparing to the raw sale prices.
>
> That being said, we can still convert the predicted log sale price to the sale price to gain some intuition about the model and dataset, which we will explore in later questions.


```python
training_val_data = pd.read_csv("cook_county_train_val.csv", index_col='Unnamed: 0')
test_data = pd.read_csv("cook_county_contest_test.csv", index_col='Unnamed: 0')
```

As a good sanity check, we should at least verify that the shape of the data matches the description.


```python
# 204792 observations and 62 features in training data
assert training_val_data.shape == (204792, 62)

# 55311 observations and 61 features in test data
assert test_data.shape == (55311, 61)

# Sale Price is provided in the training/validation data
assert 'Sale Price' in training_val_data.columns.values

# Sale Price and Log Sale Price is hidden in the test data
assert 'Sale Price' not in test_data.columns.values
assert 'Log Sale Price' not in test_data.columns.values
```

Next, we print the columns in the dataset. 

> Remember, a more detailed description of each variable is included in `codebook.txt`, which is in the same directory as this notebook. 


```python
training_val_data.columns.values
```

<!-- BEGIN QUESTION -->

<br/>
<hr style="border: 5px solid #003262;" />
<hr style="border: 1px solid #fdb515;" />

## 👥 Question 1: Human Context and Ethics

In this part of the project, we will explore the human context of our housing dataset. **You should watch [Lecture 15](https://ds100.org/su25/lecture/lec15/) before attempting this question.**

<br>

--- 

### Question 1a
Consider the following question: *"How much is a house worth?"*

Who might be interested in an answer to this question? Be sure to list at least three different parties (people or organizations) and state whether each one has an interest in seeing a low or high housing price.

*Your response should be approximately 3 to 6 sentences.*

_Type your answer here, replacing this text._

**SOLUTION**: 
- People looking to buy a home - would like values/prices to be low.
- Homeowners looking to sell - would like values to be high.
- Appraisers doing their job - have an incentive to value the home neither high nor low.
- Government looking to tax - this one has some nuance. High values mean more property tax but they might also have a goal of doing fair/accurate valuations.
- Real estate agents trying to sell a home - would like a high price to get a high commission.
- Real estate websites like Zillow estimate a selling price - would like a price that corresponds to their estimate.

<!-- END QUESTION -->

<!-- BEGIN QUESTION -->

<br>

--- 

### Question 1b

Which of the following scenarios strikes you as unfair, and why? You can choose more than one. There is no single right answer, but you must explain your reasoning. Would you consider some of these scenarios more (or less) fair than others? Why?

A. A homeowner whose home is assessed at a higher price than it would sell for.  

B. A homeowner whose home is assessed at a lower price than it would sell for. 

C. An assessment process that systematically overvalues inexpensive properties and undervalues expensive properties.  

D. An assessment process that systematically undervalues inexpensive properties and overvalues expensive properties.

*Your response for each chosen scenario should be approximately 2 to 3 sentences.*

_Type your answer here, replacing this text._

**SOLUTION**: Each scenario could be considered unfair if reasoning is provided.

A. In this scenario, the homeowner would be over-taxed, paying more than they should or possibly can. The homeowner could perceive this as unfair for several reasons: 1) their expectations of how their tax would be assessed have been violated, and 2) they have to pay more than others whose homes would sell for the same price and are thus not being treated equally under the law.  

B. In this scenario, the homeowner would be under-taxed, paying less than they should. While this might be beneficial for that homeowner, it might be unfair for other citizens of the county, who either have to make up the difference by paying higher taxes or receive substandard public services because the county collects less revenue in taxes than it otherwise would have collected.  

C. This is a regressive tax system that burdens those with less ability to pay with a higher proportional tax burden. This could conflict with principles such as equal treatment by the law, equal opportunity for social mobility, proportional contributions to shared services, and equal treatment based on race. In Cook County, communities of color hold less property wealth than white communities and would be disproportionately taxed.  

D. This is a progressive tax system that burdens those with more ability to pay with a higher proportional tax burden. This could conflict with principles such as equal treatment by the law and proportional contributions to shared services.

<!-- END QUESTION -->

<br>

---

### Question 1c

Consider a model fit to $n = 50$ training observations. Which of the following three residual plots corresponds to a model that makes property assessments resulting in **regressive** taxation? Recall from Lecture 15 that regressive taxation overvalues inexpensive properties and undervalues expensive properties. 

Assign `q1c` to the string letter corresponding to your plot choice.

We denote the response as $y$ (Log Sale Price), the prediction as $\hat{y}$, and the corresponding residual as $y - \hat{y}$. Assume that all three plots use the same vertical scale and that the horizontal line marks $y - \hat{y} = 0$. 

**Hint:** When a model overvalues a property (predicts a `Sale Price` greater than the actual `Sale Price`), what are the relative sizes of $y$ and $\hat{y}$? What about when a model undervalues a property?

<img src='images/res_plots.png' width="900px" />


```python
q1c = 'A' # SOLUTION
```


```python
grader.check("q1c")
```

## The CCAO Dataset

You'll work with the dataset from the Cook County Assessor's Office (CCAO) in Illinois. This government institution determines property taxes across most of Chicago's metropolitan areas and nearby suburbs. In the United States, all property owners must pay property taxes, which are then used to fund public services, including education, road maintenance, and sanitation. These property tax assessments are based on property values estimated using statistical models considering multiple factors, such as real estate value and construction cost.

However, this system is not without flaws. In late 2017, a lawsuit was filed against the office of Cook County Assessor Joseph Berrios for producing "[racially discriminatory assessments and taxes](https://www.chicagotribune.com/politics/ct-cook-county-board-assessor-berrios-met-20170718-story.html)." The lawsuit included claims that the assessor's office undervalued high-priced homes and overvalued low-priced homes, creating a visible divide along racial lines. Wealthy homeowners, who were typically white, paid less in property taxes, whereas [working-class, non-white homeowners paid more](https://www.chicagotribune.com/news/breaking/ct-cook-county-assessor-berrios-sued-met-20171214-story.html).

The Chicago Tribune's four-part series, "[The Tax Divide](https://www.chicagotribune.com/investigations/ct-tax-divide-investigation-20180425-storygallery.html)," delves into how this was uncovered. After "compiling and analyzing more than 100 million property tax records from the years 2003 through 2015, along with thousands of pages of documents, then vetting the findings with top experts in the field," they discovered that "residential assessments had been so far off the mark for so many years." You can read more about their investigation [here](https://apps.chicagotribune.com/news/watchdog/cook-county-property-tax-divide/assessments.html).

Make sure to watch [Lecture 15](https://ds100.org/sp25/lecture/lec15/) before answering the following questions!

<!-- BEGIN QUESTION -->

<br>

--- 

### Question 1d

What were the central problems with the earlier property tax system in Cook County as reported by the Chicago Tribune? What were the primary causes of these problems? 

*Your response should be approximately 2 to 4 sentences.*

**Note:** Along with reading the paragraph above, you will need to watch [Lecture 15](https://ds100.org/su25/lecture/lec15/) to answer this question.

_Type your answer here, replacing this text._

**SOLUTION**:

- The Cook County Assessor’s Office systematically undervalued more expensive properties and overvalued less expensive properties, resulting in a regressive property tax system that placed a disproportionate tax burden on less wealthy and non-white property owners.
- A primary cause of this regressive tax system was that wealthier homeowners were able to hire tax lawyers to appeal their tax assessments to an appeals review board. Wealthier residents who could pay for these lawyers were able to successfully lower the assessed value of their home, and thus pay less in taxes relative to the value of their home. Homeowners with fewer resources were not able to contest their assessments in a similar way. 

<!-- END QUESTION -->

<!-- BEGIN QUESTION -->

<br>

--- 

### Question 1e

In addition to being regressive, how did the property tax system in Cook County place a disproportionate tax burden on non-white property owners?

*Your response should be approximately 3 to 4 sentences.*

_Type your answer here, replacing this text._

**SOLUTION**:

Solutions could include or allude to the following:
- Wealthier homeowners often had the resources and access to the expansive tax lawyer industry in Cook County. They were able to appeal their property values more often than not, whereas less wealthy homeowners (predominantly non-white) usually did not have the resources (money, time) to appeal these rulings resulting in a disproportionate tax burden.
- There is a fixed sum of property taxes that need to be collected. This results in a zero-sum situation wherein every dollar not paid in taxes by wealthier homeowners is shifted onto less wealthy homeowners (predominantly non-white), furthering the disproportionate tax burden.

<!-- END QUESTION -->

<br>

<hr style="border: 1px solid #fdb515;" />

## 🧑‍🍳 Question 2: Preparing Data


We will next split the dataset into a training set and a validation set. We will use the training set to fit our model's parameters and the validation set to evaluate how well our model will perform on unseen data drawn from the same distribution as the training set. 

> If we used all the data to fit our model, we would not have a way to estimate model performance on **unseen data** such as the test set in `cook_county_contest_test.csv`.

In the cell below, complete the function `train_val_split` that splits `data` into two smaller `DataFrame`s named `train` and `validation`. Let `train` contain 80% of the data, and let `validation` contain the remaining 20%. **You should not import any additional libraries for this question.** 

To ensure that your code matches the solution, use the first 80% as the training set and the last 20% as the validation set. 

You should only use `NumPy` functions to generate randomness! Your answer should use the variable `shuffled_indices` defined for you. Take a look at the [documentation](https://numpy.org/doc/stable/reference/random/generated/numpy.random.permutation.html) for `np.permutation` to better understand what `shuffled_indices` contains.

**Hint:** While there are multiple solutions, one way is to create two `NumPy` arrays named `train_indices` and `validation_indices` (or any variable names of your choice) that contain a *random* 80% and 20% of the indices, respectively. Then, use these arrays to index into `data` to create your final `train` and `validation` `DataFrame`s. Remember, the values you use to partition `data` must be integers!

*The provided tests check that you not only answered correctly but ended up with the same train/validation split as our reference implementation. Testing later on is easier this way.*


```python
# This makes the train-validation split in this section reproducible across different runs 
# of the notebook. You do not need this line to run train_val_split in general.

# DO NOT CHANGE THIS LINE
np.random.seed(1337)
# DO NOT CHANGE THIS LINE

def train_val_split(data):
    """ 
    Takes in a DataFrame `data` and randomly splits it into two smaller DataFrames 
    named `train` and `validation` with 80% and 20% of the data, respectively. 
    """
    
    data_len = data.shape[0]
    shuffled_indices = np.random.permutation(data_len)
    ...
    train = ...
    validation = ...
   
    # BEGIN SOLUTION NO PROMPT
    # Set train_indices to the first 80% of shuffled_indices and and validation_indices to the rest.
    train_indices = shuffled_indices[:int(data_len * 0.8)]
    validation_indices = shuffled_indices[int(data_len * 0.8):]

    # Create train and validation sets by indexing into full_data using train_indices and validation_indices.
    train = data.iloc[train_indices]
    validation = data.iloc[validation_indices]
    
    # END SOLUTION
    return train, validation
train, validation = train_val_split(training_val_data)
```


```python
grader.check("q2")
```

<br>

<hr style="border: 1px solid #fdb515;" />

## 🎛️ Question 3: Fitting a Simple Model

Let's fit a linear regression model using the ordinary least squares (OLS) estimator. We will start with a simple model that uses only two features: the **number of bathrooms** in the household and the **log-transformed total area covered by the building** (in square feet). 

Consider the following expression for our first linear model that contains one of the features:

$$
\text{Log Sale Price} = \theta_0 + \theta_1 \cdot (\text{Bathrooms})
$$

In parallel, we will also consider a second model that contains both features:

$$
\text{Log Sale Price} = \theta_0 + \theta_1 \cdot (\text{Bathrooms}) + \theta_2 \cdot (\text{Log Building Square Feet})
$$

<br>

--- 

## Question 3a

**Without running any calculation or code**, assign `q3a` to the comparator ('>=', '>', '=', '<', '<=') that correctly completes the following statement:

We quantify the loss on our linear models using MSE (Mean Squared Error). Consider the training loss of the first model and the training loss of the second model. If we use normal equations to obtain the optimal set of parameters, we are guaranteed that:

$$
\text{Training Loss of the 1st Model} ~~  \_\_\_\_ ~~ \text{Training Loss of the 2nd Model}
$$


```python
q3a = '>=' # SOLUTION
# BEGIN SOLUTION NO PROMPT
# Since we are simply adding a new feature to our model, 
# and that will increase the complexity of our model (in the lecture you learned that 
# as the complexity of a model increases, its bias will always decrease); as a result, 
# it will recognize more patterns within the data it is trained on —— the training 
# loss will be guaranteed to be at most the same (if not lower). The key here is we 
# are only considering the training loss.
# END SOLUTION
```


```python
grader.check("q3a")
```

<br>

### Pipeline Function

In Project A1, you wrote a few functions that added features to the dataset. Instead of calling them manually one by one, it is best practice to encapsulate all of this feature engineering into one "pipeline" function. Pipelines reduce all the feature engineering to just one function call and ensures that the same transformations are applied to all data.  

Below, we combined some functions into a single helper function that outputs `X` and `Y` for the first model above. Try to understand what this function does! 

**Note 1:** We have automatically imported staff implementations of the functions you wrote in Project A1. These functions are `remove_outliers`, `add_total_bathrooms`, `find_expensive_neighborhoods`, `add_in_expensive_neighborhood`, and `ohe_wall_material`. You are welcome to copy over your own implementations if you would like.

**Note 2:** The staff implementation provided for `remove_outliers` is slightly different from what you did in Project A1. Here `remove_outliers` is exclusive for the bounds whereas in Project A1, it was inclusive for the bounds. `remove_outliers` will only output values strictly greater than the lower bound and strictly smaller than the upper bound. Feel free to still use your original implementation of the function; it shouldn't affect your score if it was done correctly but may slightly change your approach to `q5f`.


```python
from feature_func import *    # Import functions from Project A1

###### Copy any function you would like to below ######
...
#######################################################


def feature_engine_simple(data):
    # Remove outliers
    data = remove_outliers(data, 'Sale Price', lower=499)
    # Create Log Sale Price column
    data = log_transform(data, 'Sale Price')
    # Create Bathrooms column
    data = add_total_bathrooms (data)
    # Select X and Y from the full data
    X = data[['Bathrooms']]
    Y = data['Log Sale Price']
    return X, Y

# Reload the data
full_data = pd.read_csv("cook_county_train.csv")

# Process the data using the pipeline for the first model.
np.random.seed(1337)
train_m1, valid_m1 = train_val_split(full_data)
X_train_m1_simple, Y_train_m1_simple = feature_engine_simple(train_m1)
X_valid_m1_simple, Y_valid_m1_simple = feature_engine_simple(valid_m1)

# Take a look at the result
display(X_train_m1_simple.head())
display(Y_train_m1_simple.head())
```

### `.pipe`

Alternatively, we can build the pipeline using `pd.DataFrame.pipe` ([documentation](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.pipe.html)). Take a look at our use of `pd.DataFrame.pipe` below. 

The following function `feature_engine_pipe` takes in a `DataFrame` `data`, a list `pipeline_functions` containing 3-element tuples `(function, arguments, keyword_arguments)` that will be called on `data` in the pipeline, and the label `prediction_col` that represents the column of our target variable (`Sale Price` in this case). You can use this function with each of the tuples passed in through `pipeline_functions`.


```python
# Run this cell to define feature_engine_pipe; no further action is needed.
def feature_engine_pipe(data, pipeline_functions, prediction_col):
    """Process the data for a guided model."""
    for function, arguments, keyword_arguments in pipeline_functions:
        if keyword_arguments and (not arguments):
            data = data.pipe(function, **keyword_arguments)
        elif (not keyword_arguments) and (arguments):
            data = data.pipe(function, *arguments)
        else:
            data = data.pipe(function)
    X = data.drop(columns=[prediction_col])
    Y = data.loc[:, prediction_col]
    return X, Y
```

<br>

--- 

## Question 3b

It is time to prepare the training and validation data for the two models we proposed above. Use the following two cells to reload a fresh dataset and run it through the following preprocessing steps using `feature_engine_pipe`. **You will run the steps below two times: once for the first model, and once for the second model.**

- Perform a `train_val_split` on the original dataset, loaded as the `DataFrame` `full_data`. Let 80% of the set be training data, and 20% of the set be validation data. This split should be identical for both models. 
- For both the training and validation set,
    1. Remove outliers in `Sale Price`. We only consider households with a price that is greater than 499 dollars (or equivalently, a price that is 500 dollars or greater). 
    2. Apply log transformations to the `Sale Price` and the `Building Square Feet` columns to create two new columns, `Log Sale Price` and `Log Building Square Feet`.
    3. Extract the total number of Bathrooms into a new column `Bathrooms` from the `Description` column.
    4. Select the columns `Log Sale Price` and `Bathrooms` (and `Log Building Square Feet` if this is the second model). We have implemented the helper function `select_columns` for you.
    5. Return the design matrix $\mathbb{X}$ and the observed vector $\mathbb{Y}$. Note that $\mathbb{Y}$ refers to the transformed `Log Sale Price`, not the original `Sale Price`. **Your design matrix and observed vector should be `NumPy` arrays or `pandas` `DataFrame`s**.

Assign the final training data and validation data for both models to the following set of variables:

- First Model: `X_train_m1`, `Y_train_m1`, `X_valid_m1`, `Y_valid_m1`. This is already implemented for you. 
- Second Model: `X_train_m2`, `Y_train_m2`, `X_valid_m2`, `Y_valid_m2`. Please implement this in the second cell below. You may use the first model as an example.

As an example of how to work with pipelines, we have processed model 1 for you using `m1_pipelines` by passing in the corresponding pipeline functions as a list of tuples. Your task is to do the same thing for model 2. In other words, save the relevant pipeline functions for model 2 as a list of tuples and assign it to `m2_pipelines`.

As a refresher, the equations of model 1 and model 2, respectively, are:
$$
\text{Log Sale Price} = \theta_0 + \theta_1 \cdot (\text{Bathrooms})
$$


$$
\text{Log Sale Price} = \theta_0 + \theta_1 \cdot (\text{Bathrooms}) + \theta_2 \cdot (\text{Log Building Square Feet})
$$

**Note**: Do not change the line `np.random.seed(1337)` as it ensures we are partitioning the dataset the same way for both models (otherwise, their performance isn't directly comparable).


```python
# Reload the data
full_data = pd.read_csv("cook_county_train.csv")

# Apply feature engineering to the data using the pipeline for the first model
np.random.seed(1337)
train_m1, valid_m1 = train_val_split(full_data)

# Helper function
def select_columns(data, *columns):
    """Select only columns passed as arguments."""
    return data.loc[:, columns]

# Pipelines, a list of tuples
m1_pipelines = [
    (remove_outliers, None, {
        'variable': 'Sale Price',
        'lower': 499,
    }),
    (log_transform, None, {'col': 'Sale Price'}),
    (add_total_bathrooms, None, None),
    (select_columns, ['Log Sale Price', 'Bathrooms'], None)
]

X_train_m1, Y_train_m1 = feature_engine_pipe(train_m1, m1_pipelines, 'Log Sale Price')
X_valid_m1, Y_valid_m1 = feature_engine_pipe(valid_m1, m1_pipelines, 'Log Sale Price')

# Take a look at the result
# It should be the same above as the result returned by feature_engine_simple
display(X_train_m1.head())
display(Y_train_m1.head())
```


```python
# DO NOT CHANGE THIS LINE
np.random.seed(1337)
# DO NOT CHANGE THIS LINE

# Process the data using the pipeline for the second model
train_m2, valid_m2 = ..., ...

m2_pipelines = ...

X_train_m2, Y_train_m2 = ..., ...
X_valid_m2, Y_valid_m2 = ..., ...

# BEGIN SOLUTION NO PROMPT
train_m2, valid_m2 = train_val_split(full_data)

m2_pipelines = [
    (remove_outliers, None, {
        'variable': 'Sale Price',
        'lower': 499,
    }),
    (log_transform, None, {'col': 'Sale Price'}),
    (log_transform, None, {'col': 'Building Square Feet'}),
    (add_total_bathrooms, None, None),
    (select_columns, ['Log Sale Price', 'Bathrooms', 'Log Building Square Feet'], None)
]

X_train_m2, Y_train_m2 = feature_engine_pipe(train_m2, m2_pipelines, 'Log Sale Price') 
X_valid_m2, Y_valid_m2 = feature_engine_pipe(valid_m2, m2_pipelines, 'Log Sale Price')
# END SOLUTION

# Take a look at the result
display(X_train_m2.head())
display(Y_train_m2.head())
```


```python
grader.check("q3b")
```

<br>

--- 

## Question 3c

Finally, let's do some regression!

We first initialize a `sklearn.linear_model.LinearRegression` object [(documentation)](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html) for both of our models. We set the `fit_intercept = True` to ensure that the linear model has a non-zero intercept (i.e., a bias term).


```python
linear_model_m1 = lm.LinearRegression(fit_intercept=True)
linear_model_m2 = lm.LinearRegression(fit_intercept=True)
```

Now it's time to fit our linear regression model. Use the cell below to fit both models. Then, use the fitted models to compute the predicted values of `Log Sale Price` for the training data and the predicted values of `Log Sale Price` for the validation data.

Assign the predicted values from both of your models on the training and validation set to the following variables:

- For the first Model, assign the predicted values for the **training set** to `Y_fitted_m1`, and predicted values for the **validation set** to `Y_predicted_m1`.
- For the second model, assign the predicted values for the **training set** to `Y_fitted_m2`, and the predicted values for the **validation set** to `Y_predicted_m2`.

**Note**: To make sure you understand how to compute the correct predicted values for both the training and validation data set, there won't be any hidden tests for this part.


```python
# Fit the 1st model
...
linear_model_m1.fit(X_train_m1, Y_train_m1) # SOLUTION NO PROMPT
# Compute the fitted and predicted values of Log Sale Price for 1st model
Y_fitted_m1 = linear_model_m1.predict(X_train_m1) # SOLUTION
Y_predicted_m1 = linear_model_m1.predict(X_valid_m1) # SOLUTION

# Fit the 2nd model
...
linear_model_m2.fit(X_train_m2, Y_train_m2) # SOLUTION NO PROMPT
# Compute the fitted and predicted values of Log Sale Price for 2nd model
Y_fitted_m2 = linear_model_m2.predict(X_train_m2) # SOLUTION
Y_predicted_m2 = linear_model_m2.predict(X_valid_m2) # SOLUTION
```


```python
grader.check("q3c")
```

<br>

<hr style="border: 1px solid #fdb515;" />

## 📊 Question 4: Evaluate Our Simple Model

<br>

--- 

Let's now move into the analysis of our two models!


```python
def rmse(predicted, actual):
    """
    Calculates RMSE from actual and predicted values.
    Input:
      predicted (1D array): Vector of predicted/fitted values
      actual (1D array): Vector of actual values
    Output:
      A float, the RMSE value.
    """
    return np.sqrt(np.mean((actual - predicted)**2))
```

<!-- BEGIN QUESTION -->

<br>

--- 

## Question 4a

We can assess a model's performance and quality of fit with a plot of the residuals ($y-\hat{y}$) versus the observed outcomes ($y$).

In the cell below, use `plt.scatter` [(documentation)](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.scatter.html) to plot the **model 2** residuals of `Log Sale Price` versus the original `Log Sale Price` values. For this part, you only need to plot the residuals and outcomes for the **validation data**.

- You should also **ensure that the dot size and opacity in the scatter plot are set appropriately** to reduce the impact of overplotting as much as possible. However, with such a large dataset, it is difficult to avoid overplotting entirely. 


```python
# BEGIN SOLUTION NO PROMPT
plt.scatter(
    x=Y_valid_m2, 
    y=Y_valid_m2 - Y_predicted_m2, 
    s=3,
    alpha=.25
)
plt.xlabel('Original Log Sale Price: $y$')
plt.ylabel('Residual Model: $y - \hat{y}$')
plt.title("Residuals vs. Original Log Sale Price of the 2nd Model on validation Data");
# END SOLUTION
```

<!-- END QUESTION -->

<br>

--- 

## Question 4b

Based on the structure you see in your plot, does this model appear to correspond to _regressive_, _fair_, or _progressive_ taxation?

Assign "regressive", "fair" or "progressive" to `q4b` in the cell below accordingly.



```python
q4b = "regressive" # SOLUTION
```


```python
grader.check("q4b")
```

<br>

--- 

## Question 4ci

`k`-fold cross validation (CV) allows us to more accurately evaluate our models than a single train-validation split. In `k`-fold CV, every data point is used in model training at some point. 

> Heads up: You should use `k`-fold cross validation to evaluate the different models you create in Question 5, as you will have limited submissions per day on Pensieve to assess your test RMSE. 

In this HW, we won't use `k`-fold CV to optimize for hyperparameters like we will in Lab 8, since OLS does not have any hyperparameters.

Instead, we will use `k`-fold cross validation to generate `k` estimates of the test set RMSE. These `k` RMSEs might be helpful when deciding between models in Question 5.   

Below, you will implement `compute_CV_error`. `compute_CV_error` should:
1. Use `sklearn`'s `KFold.split` ([documentation](http://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html))  function to generate `k` splits of the training data. Note that `KFold.split` returns the indices of the data for each split.
2. For **each** split:
    1. Assign the folds to training and validation based on the split indices and desired features.
    2. Train the model on the training folds, and compute the RMSE on the validation fold.
3. Finally, return a **list** of the RMSEs computed for each validation fold. 
    
**Hint:**  This should be very similar to your implementation of `compute_CV_error` in Lab 8, but instead of returning an aggregated average of the folds, return the list of `k` RMSEs.
    
**Note:** The tests for this subpart only check the return value of `compute_CV_error` is a list of the correct length, 4cii will check for correctness.


```python
from sklearn.model_selection import KFold

def compute_CV_error(X_train, Y_train, folds=10):
    '''
    Split the training data into `k` subsets.
    For each subset, 
        - Fit a model holding out that subset.
        - Compute the MSE on that subset (the validation set).
    You should be fitting `k` models in total.
    Return a list of `k` RMSEs.

    Args:
        model: An sklearn model with fit and predict functions. 
        X_train (DataFrame): Training data.
        Y_train (Series): Label.
    
    Return:
         A list of `k` RMSEs.
    '''
    model = lm.LinearRegression(fit_intercept=True) # Use model that Question 5 requires.
    kf = KFold(n_splits=folds)
    validation_errors = []
    
    for train_idx, valid_idx in kf.split(X_train):
        # Split the data
        split_X_train, split_X_valid = ..., ...
        split_Y_train, split_Y_valid = ..., ...

        # Fit the model on the training split
        ...
        
        # Compute the RMSE on the validation split
        error = ...

        # BEGIN SOLUTION NO PROMPT
        # Split the data
        split_X_train, split_X_valid = X_train.iloc[train_idx], X_train.iloc[valid_idx]
        split_Y_train, split_Y_valid = Y_train.iloc[train_idx], Y_train.iloc[valid_idx]
      
      
        # Fit the model on the training split
        model.fit(split_X_train, split_Y_train)
        
        error = rmse(model.predict(split_X_valid), split_Y_valid)
        # END SOLUTION

        validation_errors.append(error)

    return validation_errors
```


```python
grader.check("q4ci")
```

<br>

--- 

## Question 4cii

Use `compute_CV_error` to generate two lists of RMSEs generated by 4-fold cross validation: one list for Model 1 and one list for Model 2. Assign these lists to `cv_m1` and `cv_m2`, respectively. 

To ensure the tests run as expected and the correct answers align with the tests, please do not change the random seed used in this question.


```python
# DO NOT CHANGE THIS LINE
np.random.seed(1337)

# MODIFY THESE LINES
cv_m1 = compute_CV_error(X_train_m1, Y_train_m1, folds=4) # SOLUTION
cv_m2 = compute_CV_error(X_train_m2, Y_train_m2, folds=4) # SOLUTION
print(f"The RMSE errors for 4-fold cross-validation on Model 1 were: {cv_m1}")
print(f"The RMSE errors for 4-fold cross-validation on Model 2 were: {cv_m2}")
```


```python
grader.check("q4cii")
```

While our simple model explains some of the variability in price, there is certainly still a lot of room for improvement —— one reason is we have been only using 1 or 2 features (out of a total of 70+)! In the next part, you will engineer and incorporate more features to improve the model's fairness and accuracy.

<br>

<hr style="border: 1px solid #fdb515;" />

# 🏗️ Question 5

It is time to build your own model! Here's what's next:

1. You will conduct feature engineering on your training data using the `feature_engine_final` function (defined in `q5d`), and you will fit and evaluate the model with the training data.
2. You will process the test data with `feature_engine_final`, use the trained model to predict `Log Sale Price` for the test data, transform the predicted and original log-dollar values back to the dollar scale (by using `delog`), and compute the test RMSE.

Your goal in Question 5 is to:

* Define a function to perform feature engineering and produce a design matrix for modeling.
* Apply this feature engineering function to the training data and use it to train a model that can predict the `Log Sale Price` of houses.
* Use this trained model to predict the `Log Sale Price`s of the test set. Remember that our test set does not contain the true `Sale Price` of each house –— your model can only predict them! 
* Submit your predicted `Log Sale Price`s on the test set to Pensieve.


Right under the grading scheme, we will outline some important Datahub logistics. **Please make sure you read this carefully to avoid running into memory issues later!**

* Question 5a (Not graded): You will explore possible features for your model.
* Question 5b (Not graded): You will perform EDA on the dataset. 
* Question 5c (Not graded): You can define feature engineering helper functions. 
* Question 5d (**Graded!**): You will create your design matrix and train a model. 
* Question 5e (Not graded): You will fit and evaluate your model. 
* Question 5f (**Graded!**): You will generate the predictions for the test set.

### Grading Scheme

Your grade for Question 5 will be based on your model's RMSE when making predictions on the training set, as well as your model’s RMSE when making predictions on the test set. The tables below provide scoring guidelines. If your RMSE lies in a particular range, you will receive the number of points associated with that range.

**Important**: While your training RMSE can be checked at any time in this notebook, your test RMSE can only be checked by submitting your model’s predictions to Pensieve. **You will only be able to submit your test set predictions to Pensieve up to 8 times per day**. Attempts will not carry over across days, so we recommend planning ahead to make sure you have enough time to finetune your model! 

The thresholds are as follows:

Points | 3 | 2 | 1 | 0
--- | --- | --- | --- | ---
Training RMSE | Less than 0.7 | [0.7, 1.0) | [1.0, 2.0) | More than 2.0

Points | 3 | 2 | 1 | 0
--- | --- | --- | --- | ---
Test RMSE | Less than 0.8 | [0.8, 1.2) | [1.2, 2.4) | More than 2.4

An RMSE of 1 on the natural log scale is equivalent to a typical **multiplicative error** of $e \approx 2.718$. 

In other words, an RMSE of 1 on the log scale could be *roughly* interpreted as follows: Typically, our predictions are different from actual prices by a factor of 2.718. 

Example intuition: Let's say for one data point our actual home price is $e^{12} \approx \$162,500$. The predicted home price is $e^{13} \approx 442,000$. On the log scale, the actual home price is 12, and the predicted price is 13. So, our log error is 1. This is equivalent to a multiplicative error of $\frac{\$442,000}{\$162,500} \approx e \approx 2.718$. 

<br><br>

---
## Some notes before you start

- **If you are running into memory issues, restart the kernel and only run the cells you need to.** The cell below (question cell) contains most to all of the imports necessary to successfully complete this portion of the project. You do not need to rerun the cell at the top of this notebook to complete Question 5. The autograder will have more than 4GB of memory, so you will not lose credit as long as your solution to Question 5 is within the total memory (4GB) limits of Datahub. By default, we reset the memory and clear all variables using `%reset -f`. If you want to delete specific variables, you may also use `del` in place of `%reset -f%`. For example, the following code will free up memory from data used for older models: `del training_val_data, test_data, train, validation, X_train_m1, X_valid_m1, X_train_m2, X_valid_m1`. Our staff solution can be run independently from all other questions, so we encourage you to do the same to make debugging easier.
- **If you need the data again after deleting the variables or resetting, you must reload them again from earlier in the notebook.**
- You will be predicting `Log Sale Price` on the data stored in `cook_county_contest_test.csv`. 
- You MUST remove any additional new cells you add before submitting to Pensieve to avoid any autograder errors. 
- **You can only submit your test set prediction CSV file to Pensieve up to 8 times per day. Start early!** In the case that you are approved for an extension, you will be granted 8 more submissions for each day the deadline has been extended.

**PLEASE READ THE ABOVE MESSAGE CAREFULLY!**


```python
# The 3 lines below to clean up memory from previous questions and reinitialize Otter!
# If you want to refer to any functions or variables you defined at any point earlier in the project, 
# Place them in the cell under Question 5c so that you can access them after the memory is reset.
# If you think you will not run into any memory issues, you are free to comment out the next 3 lines as well.

%reset -f                               
import otter                            
grader = otter.Notebook("projA2.ipynb")

# Imports all the necessary libraries again

import numpy as np
import pandas as pd
from pandas.api.types import CategoricalDtype

%matplotlib inline
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import linear_model as lm

import warnings
warnings.filterwarnings("ignore")

import zipfile
import os

from ds100_utils import *
from feature_func import *

from sklearn.preprocessing import OneHotEncoder
```

<br>

---

## Question 5a: Finding Potential Features

**This question is not graded** – it is intended to give helpful guidance on how to get started with feature engineering in `q5d`. You may write as little or as much as you would like here; it will not factor into your grade. 

Read the documentation about the dataset in `codebook.txt`, located in this directory. Is there any data you think may be related to housing prices? You may want to take note of them below for future reference.

**SOLUTION**:

Answers may vary. Some potential features include `Land`/`Building Square Feet`, `Age`, and `Bathrooms` which in real life are the factors that impact housing prices.  

<br>

---

## Question 5b: More EDA


**This question is not graded** – it is intended to give helpful guidance on how to get started with feature engineering. You may write as little or as much as you would like here; it will not factor into your grade. 

Use the scratch space below to conduct any additional EDA you would like to see. You may use this space to make additional plots to help you visualize the relationship between variables or compute any relevant summary statistics. You are free to add any number of cells as needed below and before the next question. You may find it helpful to review Project A1 and the techniques we explore there.

Some potential ideas:
    
* Plot the distribution of a variable. Is this variable heavily skewed? Are there any outliers? This can inform how you engineer your features later on.

* Make a scatter plot between a continuous feature and the outcome. Is there a relationship? Is there a transformation that may linearize the relationship?

* Make a plot of a categorical/discrete feature and the outcome. Is there a relationship? How can we transform this categorical data into numerical features that can be useful for OLS?

* Find the correlation coefficient between features and the outcome. Is there a strong relationship between the two? Can you find the correlation coefficient between different transformations of the feature and the outcome?

</details>


```python
# Add any EDA code below
# BEGIN SOLUTION NO PROMPT
# Example of cont vs. cont
data = pd.read_csv("cook_county_train.csv", index_col='Unnamed: 0')
data = remove_outliers(data, 
                               variable='Sale Price', 
                               lower=np.percentile(data['Sale Price'], 1), 
                               upper=np.percentile(data['Sale Price'], 97))
data["Log Sale Price"] = np.log(data["Sale Price"])

plt.figure(figsize=(10, 15))
plt.subplot(3, 2, 1)
plt.scatter(np.log(data["Building Square Feet"]+1), data["Log Sale Price"], alpha=0.1)
plt.ylabel("Log Sale Price")
plt.xlabel("Log Building Square Feet")

plt.subplot(3, 2, 2)
plt.scatter(np.log(data["Land Square Feet"]+1), data["Log Sale Price"], alpha=0.1)
plt.ylabel("Log Sale Price")
plt.xlabel("Log Land Square Feet")

plt.subplot(3, 2, 3)
# Impute with mean
impute_estimate_building = np.mean(data["Estimate (Building)"]) # save for later use
data.loc[data["Estimate (Building)"]<1, "Estimate (Building)"] = np.mean(data["Estimate (Building)"])
plt.scatter(np.log(data["Estimate (Building)"]), data["Log Sale Price"], alpha=0.1)
plt.ylabel("Log Sale Price")
plt.xlabel("Log Estimate (Building)")

plt.subplot(3, 2, 4)
impute_estimate_land = np.mean(data["Estimate (Land)"]) # save for later use
data.loc[data["Estimate (Land)"]<1, "Estimate (Land)"] = np.mean(data["Estimate (Building)"])
plt.scatter(np.log(data["Estimate (Land)"]), data["Log Sale Price"], alpha=0.1)
plt.ylabel("Log Sale Price")
plt.xlabel("Log Estimate (Land)")

plt.subplot(3, 2, 5)
plt.scatter(data["Age"], data["Log Sale Price"], alpha=0.1)
plt.ylabel("Log Sale Price")
plt.xlabel("Age");
# END SOLUTION
```

<br>

---

## Question 5c: Defining Helper Function or Helper Variables

**This question is not graded, but we suggest that you put all your helper functions below for readability and ease of testing.** Use this space below to define any additional helper functions you may use in your final model. These can be transformation functions you identified in the optional question above. 


```python
# Define any additional helper functions or variables you need here
# BEGIN SOLUTION NO PROMPT
def ohe(data, labels):
    """
    One-hot-encodes a column.
    """
    assert isinstance(labels, list), "must be list of columns to OHE"
    oh_enc = OneHotEncoder()
    oh_enc.fit(data[labels])
    dummies = pd.DataFrame(oh_enc.transform(data[labels]).todense(), 
                           columns=oh_enc.get_feature_names_out(),
                           index = data.index)
    return data.join(dummies), oh_enc.get_feature_names_out()

def add_total_rooms(data):
    """
    Input:
      data (DataFrame): a DataFrame containing at least the Description column.
    """
    with_rooms = data.copy()
    rooms_regex = r'has a total of (\d+) rooms'
    bathrooms_regex = r' ([^\s]+) of which are bathrooms'
    bedrooms_regex = r'(\d+) of which are bedrooms'
    stories_regex = r'\s(\w+)-story'
    rooms = with_rooms['Description'].str.extract(rooms_regex).astype(float)
    bedrooms = with_rooms['Description'].str.extract(bedrooms_regex).astype(float)
    bathrooms = with_rooms['Description'].str.extract(bathrooms_regex).astype(float)
    stories = with_rooms['Description'].str.extract(stories_regex)
    with_rooms['Rooms'] = rooms
    with_rooms['Bedrooms'] = bedrooms
    with_rooms['Bathrooms'] = bathrooms
    with_rooms['Stories'] = stories
    return with_rooms

def sigmoid(s, center):
    return 1/(1+np.exp(s-center))

def bin_col(data, colname, granularity):
    
    """Puts a numerical column into categorical bins by granularity.
    Credit: Sherry Fan"""
    data = data.copy()
    min_val = min(data[colname])
    data[colname + " Bin"] = ((data[colname] - min_val)//granularity).astype(str)
    return data

def find_good_transformations(data, cols):
    """ Currently unused, but good suggestion to students to implement something like this! """
    transforms = {'log': np.log, 'square': np.square, 'sqrt': np.sqrt}
    corrs = []
    for col in cols:
        for t in transforms:
            f = transforms[t]
            corrs.append([col, t, np.corrcoef(f(data[col]), data['Log Sale Price'])[0, 1]])
    return list(sorted(corrs, key = lambda x: -x[2]))

def rank_neighborhoods_trans(data, metric=np.median):
    """
    Input:
      data (DataFrame): should contain at least a string-valued Neighborhood
        and a numeric 'Sale Price' column
      metric (function): function used for aggregating the data in each neighborhood.
        for example, np.median for median prices

    Output:
      data with bin ohe columns
    """
    
    data["Neighborhood Code map"] = data['Neighborhood Code'].replace(neighborhood_map)
    data = bin_col(data, "Neighborhood Code map", 6)
    data["Neighborhood Code map Bin"] = data["Neighborhood Code map Bin"].astype("int")
    #print(len(data["Town and Neighborhood map Bin"].value_counts()))
    data, ohe_cols_neighborhood = ohe(data, ["Neighborhood Code map Bin"])
    ohe_cols_neighborhood = ohe_cols_neighborhood.tolist()
    possible = (neighborhood_map//6).unique()
    for n in possible:
        colname = "Neighborhood Code map Bin"+"_"+str(n)
        if colname not in data.columns:
            data[colname] = 0
            ohe_cols_neighborhood += [colname]
    data["Neighborhood Code map Bin"] = data["Neighborhood Code map Bin"].astype("int")**2
    return data, ohe_cols_neighborhood

#print(len(data["Town Code"].value_counts()))
#print(len(data["Neighborhood Code"].value_counts()))
#print(len(data["Town and Neighborhood"].value_counts()))

    # neighborhood_map = data.groupby('Neighborhood Code', as_index=False)\
    #     .aggregate({'Log Sale Price':np.median})\
    #     .sort_values(by='Log Sale Price', ignore_index=True)["Neighborhood Code"]
    # neighborhood_map = pd.Series(neighborhood_map.index.values, index=neighborhood_map)
    # neighborhood_map = neighborhood_map.astype("int")
    # data_neighborhood, ohe_cols_neighborhood = rank_neighborhoods_trans(data, metric=np.median)
    # print(len(ohe_cols_neighborhood))
    # sns.boxplot(x='Neighborhood Code map Bin', y='Log Sale Price', data=data_neighborhood)
    
    # display(data.corr()["Log Sale Price"].sort_values().tail(15))
    
    # data = pd.read_csv("cook_county_train.csv", index_col='Unnamed: 0')
    # data["Log Sale Price"] = data["Sale Price"]
    # townAvg = (data.groupby("Town and Neighborhood")[["Log Sale Price"]]
    #                    .median().rename({"Log Sale Price": "Log Area Price"}, axis = 1))

# display(townAvg)

# END SOLUTION
```

<br>

---

## Question 5d: Defining The Pipeline Function

**This question is graded.**

Akin to Question 4, you should encapsulate as much of your workflow into functions as possible. In the cell below, you should select better features and define your own feature engineering pipeline inside the function `feature_engine_final`. Use of `.pipe` is not required, but you are welcome to incorporate it! 

**You must not change the parameters inside `feature_engine_final`. Do not edit the two lines at the end of the question cell below. They are helper functions that define a linear model, fit your data, and compute RMSE. If you do, you will receive no credit for this question.** 

Additional requirements:
- Any feature engineering techniques that involve referencing `Sale Price` or `Log Sale Price` (for example, removing outlying `Sale Price` values from the training data) should be performed under the condition `if not is_test_set:`, which is provided in the cell below.
- All other feature engineering techniques should be applied to both the training and test sets. This means that you should perform them under the condition `else:`, provided in the cell below.
- When `is_test_set` is `True`, your function should return only the design matrix, `X`.
- When `is_test_set` is `False`, your function should return both the design matrix and the response variable `Y` (the `Log Sale Price` column).

**Hints:**
-  Some features may have missing values in the test set but not in the training/validation set. Make sure `feature_engine_final` handles missing values appropriately for each feature.
- We have imported all feature engineering functions from Project A1 for you. You do not have access to the `feature_func.py` file with the function body and definitions, but they work as defined in Project A1. Feel free to use them as you see fit!
- You may wish to consider removing outlying datapoints from the training set before fitting your model. You may not, however, remove any datapoints from the test set (after all, the CCAO could not simply "refuse" to make predictions for a particular house!)
- As you finetune your model, you may unintentionally consume too much Datahub memory, causing your kernel to crash. See `q5a` for guidance on how to resolve this!!

**Note:** If you run into any errors, the [Proj. A2 Common Mistakes](https://ds100.org/debugging-guide/projA2/projA2.html) section of the [Data 100 Debugging Guide](https://ds100.org/debugging-guide) may be a helpful resource.


```python
# Please include all of your feature engineering processes inside this function.
# Do not modify the parameters of this function.
def feature_engine_final(data, is_test_set=False):
    # Whenever you access 'Log Sale Price' or 'Sale Price', make sure to use the
    # condition is_test_set like this:
    if not is_test_set:
        # Processing for the training set (i.e. not the test set)
        # CAN involve references to sale price!
        # CAN involve filtering certain rows or removing outliers
        data['Log Sale Price'] = np.log(data['Sale Price'])
        ...
    else:
        # Processing for the test set
        # CANNOT involve references to sale price!
        # CANNOT involve removing any rows
        ...
        
    # Processing for both test and training set
    # CANNOT involve references to sale price!
    # CANNOT involve removing any rows
    ...
    
    # BEGIN SOLUTION NO PROMPT
    if not is_test_set:
    
        # Remove outliers
        data = remove_outliers(data, 
                               variable='Sale Price', 
                               lower=np.percentile(data['Sale Price'], 1), 
                               upper=np.percentile(data['Sale Price'], 97))
        # Apply Log Transform
        data['Log Sale Price'] = np.log(data['Sale Price'])
        
    # Credit: modified from Sherry Fan submission    
    data["Log Building Square Feet"] = np.log(data["Building Square Feet"]+1)
    data["Log Land Square Feet"] = np.log(data["Land Square Feet"]+1)                                      
    data.loc[data["Estimate (Building)"]<1, "Estimate (Building)"] = impute_estimate_building
    data.loc[data["Estimate (Land)"]<1, "Estimate (Land)"] = impute_estimate_land
    data["Log Estimate (Building)"] = np.log(data["Estimate (Building)"])
    data["Log Estimate (Land)"] = np.log(data["Estimate (Land)"])
    #data = data.join(townAvg, on = "Town and Neighborhood")

    room_shift = 7
    bed_shift = 4
    data = add_total_rooms(data)
    data['Rooms'] = sigmoid(np.clip(data['Rooms'], a_min=0, a_max=13), room_shift)
    data, ohe_cols_stories = ohe(data, ["Stories"])                      
    data['Bedrooms'] = sigmoid(np.clip(data["Bathrooms"], a_min=0, a_max=8), bed_shift)
    data['Bathrooms'] = np.clip(data["Bathrooms"], a_min=0, a_max=8)
                                          
    data = bin_col(data, "Latitude", 0.05)
    data = bin_col(data, "Longitude", 0.05)
    data['LatLon Area'] = data['Latitude Bin'] + "_" + data["Longitude Bin"]
    data, ohe_cols_LatLon = ohe(data, ["LatLon Area"])
   
    data, ohe_cols_prop = ohe(data, ["Property Class"]) 
    data, ohe_cols_fire = ohe(data, ["Fireplaces"]) 
    #data, ohe_cols_neighborhood = rank_neighborhoods_trans(data, metric=np.median)
    data, ohe_cols_twon = ohe(data, ["Town Code"])
    
    cols = ['Log Building Square Feet', 'Log Land Square Feet', 'Log Estimate (Land)', \
            'Log Estimate (Building)', 'Road Proximity', 'Rooms', 'Bedrooms', 'Bathrooms'] \
            + ohe_cols_stories[:-1].tolist()  + ohe_cols_prop[:-1].tolist()
        
    if is_test_set:
        data = data[cols]
        X = data
        X = data.fillna(0)
        #X = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 0.00001)
        return X
    else:
        cols = ['Log Sale Price'] + cols
        data = data[cols]
        X = data.drop(['Log Sale Price'], axis = 1)
        X = X.fillna(0)
        #X = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 0.00001)
        Y = data.loc[:, 'Log Sale Price']
        return X, Y

    
    # END SOLUTION
    
    # Return predictors (X) and response (Y) variables separately
    if is_test_set:
        # Predictors 
        X = ...
        X = data # SOLUTION NO PROMPT
        X = data.fillna(0) # SOLUTION NO PROMPT
        X = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 0.00001) # SOLUTION NO PROMPT
        return X
    else:
        # Predictors. Your X should not include Log Sale Price!
        X = ...
        # Response variable
        Y = ...
        
        X = data.drop(['Log Sale Price'], axis = 1) # SOLUTION NO PROMPT
        X = X.fillna(0) # SOLUTION NO PROMPT
        X = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 0.00001) # SOLUTION NO PROMPT
        Y = data.loc[:, 'Log Sale Price'] # SOLUTION NO PROMPT
        return X, Y

# DO NOT EDIT THESE TWO LINES!
check_rmse_threshold = run_linear_regression_test_optim(lm.LinearRegression(fit_intercept=True), feature_engine_final, 'cook_county_train.csv', None, False)
print("Current training RMSE:", check_rmse_threshold.loss)
print("You can check your grade for your prediction as per the grading scheme outlined at the start of Question 5")
```


```python
grader.check("q5d")
```

<br>

---

## Question 5e: Fit and Evaluate your Model

**This question is not graded.** Use this space below to evaluate your models. Some ideas are listed below. 

**Note:** For grading purposes, you should use a `sklearn` default `LinearRegression()` model with intercept term. Do not modify any hyperparameter in `LinearRegression()`, and focus on feature selection or hyperparameters of your own feature engineering function.

It may also be helpful to calculate the RMSE directly as follows:

$$RMSE = \sqrt{\dfrac{\sum_{\text{houses in the set}}(\text{actual log price for house} - \text{predicted log price for house})^2}{\text{number of houses}}}$$

A function that computes the RMSE is provided below. Feel free to use it if you would like calculate the RMSE for your training set.


```python
def rmse(predicted, actual):
    """
    Calculates RMSE from actual and predicted values.
    Input:
      predicted (1D array): Vector of predicted/fitted values
      actual (1D array): Vector of actual values
    Output:
      A float, the RMSE value.
    """
    return np.sqrt(np.mean((actual - predicted)**2))
```

<details>
    <summary>[<b>Click to Expand</b>] Hints: </summary>
    
Train set:

* Check your RMSE. Is this a reasonable number? You may use our grading scheme as a reference. Keep in mind that training error is generally less than testing error. Recall that an error of 1 on a natural log scale is equivalent to a **multiplicative error** of $e \approx 2.718$. In other words, an RMSE of 1 on the log scale could be *roughly* interpreted as follows: Typically, our predictions are different from actual prices by a factor of 2.718. For example, if we predict \$1000, the actual home price might be around $\$1000*2.718=\$2718$ or $\$1000/2.718=\$368$.

Test set:
* Find the original data shape at the beginning of the notebook (in the provided assert statement). What should the output shape be?

* Since test and training/validation sets come from the same population (recall that test and training/validation sets are a random split from larger data), we expect our test prediction to have a similar range as the validation data. Plot the observed training (Log) Sale Price and the predicted (Log) Sale Price. Are the ranges similar? Do you have any unreasonable extreme prediction that cannot be exponentiated?

* We cannot compute test RMSE directly since we do not have the observed values. Perform cross-validation (feel free to use `compute_CV_error` from 4c) to estimate your test error. Recall that we are treating the validation set as unseen data.
    
</details>


```python
# Use this space to evaluate your model
# if you reset your memory, you need to define the functions again
# BEGIN SOLUTION NO PROMPT
def train_val_split(data):
    data_len = data.shape[0]
    shuffled_indices = np.random.permutation(data_len)
    train_indices = shuffled_indices[:int(data_len * 0.8)]
    validation_indices = shuffled_indices[int(data_len * 0.8):]
    train = data.iloc[train_indices]
    validation = data.iloc[validation_indices]
    return train, validation
def rmse(predicted, actual):
    return np.sqrt(np.mean((actual - predicted)**2))

data = pd.read_csv("cook_county_train.csv", index_col='Unnamed: 0')
train, validation = train_val_split(data)
final_model = lm.LinearRegression(fit_intercept=True)
trainX, trainY = feature_engine_final(train) 
validationX = feature_engine_final(validation, is_test_set=True)

print(str(trainX.shape[1]) + " features are used")

# depending on random split some ohe columns might be missing
missing = set(trainX) - set(validationX.columns)
for m in missing:
    validationX[m] = 0
missing =  set(validationX.columns) - set(trainX)
for m in missing:
    trainX[m] = 0

final_model.fit(trainX, trainY)

Y_fitted = final_model.predict(trainX)
Y_predicted = final_model.predict(validationX)

training_error_delog = rmse(Y_fitted, trainY)
validation_error_delog = rmse(Y_predicted, np.log(validation["Sale Price"]))
print("\nModel \nTraining RMSE: {}\nValidation RMSE: {}\n".format(training_error_delog, validation_error_delog))

# END SOLUTION
```

<br>

---

## Question 5f: Submission

**This question is graded.**

Recall that the test set provided to you in `cook_county_contest_test.csv` does not contain values for the true `Sale Price` or `Log Sale Price` of each house. You can only compute predictions of `Log Sale Price`. 

To determine your model's RMSE on the test set, you will submit the predictions made by your model to Pensieve. There, we will run checks to see what your test RMSE is by considering the (hidden) true values of `Log Sale Price` for the observations in the test set. 

Your score on this section will be determined by the grading scheme outlined at the start of Question 5. **Remember that you can only submit your test set predictions to Pensieve up to 8 times per day. Plan your time to ensure that you can adjust your model as necessary, and please test your model's performance using cross-validation before making any submissions.** 

- For more on cross-validation, check [Lecture 16](https://ds100.org/sp25/lecture/lec16/). In particular, the [Lecture 16 notebook](https://data100.datahub.berkeley.edu/hub/user-redirect/git-pull?repo=https%3A%2F%2Fgithub.com%2FDS-100%2Fsp25-student&urlpath=lab%2Ftree%2Fsp25-student%2Flecture%2Flec16%2Flec16.ipynb&branch=main) may be helpful here. Feel free to use `compute_CV_error` from 4c as well! 

To determine the error on the test set, please submit your predictions on the test set to the Pensieve assignment **Project A2 Test Set Predictions**. The CSV file to submit is generated below, and you should not modify the cell below. Simply download the CSV file, and submit it to the appropriate Pensieve assignment.

**You will not receive credit for the test set predictions (i.e., up to 3 points) unless you submit to this assignment**!!

**Note:** If you run into any errors, the [Proj. A2 Common Mistakes](https://ds100.org/debugging-guide/projA2/projA2.html) section of the [Data 100 Debugging Guide](https://ds100.org/debugging-guide) may be a helpful resource.


```python
from datetime import datetime
from IPython.display import display, HTML

Y_test_pred = run_linear_regression_test(lm.LinearRegression(fit_intercept=True), feature_engine_final, None, 'cook_county_train.csv', 'cook_county_contest_test.csv', 
                                         is_test = True, is_ranking = False, return_predictions = True
                                         )

# Construct and save the submission:
submission_df = pd.DataFrame({
    "Id": pd.read_csv('cook_county_contest_test.csv')['Unnamed: 0'], 
    "Value": Y_test_pred,
}, columns=['Id', 'Value'])
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
filename = "submission_{}.csv".format(timestamp)
submission_df.to_csv(filename, index=False)

#print('Created a CSV file: {}.'.format("submission_{}.csv".format(timestamp)))
display(HTML("Download your test prediction <a href='" + filename + "' download>here</a>."))
print('You may now upload this CSV file to Pensieve for scoring.')#
```


```python
# Scratch space to check if your prediction is reasonable. See 5e for hints. 
# We will not reset the submission count for mis-submission issues.
submission_df["Value"].describe()
```

Congratulations on finishing your prediction model for home sale prices in Cook County! In the following section, we'll delve deeper into the implications of predictive modeling within the CCAO case study, especially because statistical modeling is how the CCAO valuates properties. 

Refer to [Lecture 15](https://ds100.org/sp25/lecture/lec15/) if you're having trouble getting started!

<br>

<hr style="border: 1px solid #fdb515;" />

## 🫚 Question 6: Exploring RMSE

In this question, we will explore what RMSE means in the context of predicting house prices. We will go through different ways of visualizing the performance your model and see how it relates to questions about property taxes. 

In the cell below, we create the `preds_df` `DataFrame` for use in this question.

<br>

---


```python
# Run the cell below; no further action is needed
train_df = pd.read_csv('cook_county_train.csv')
X, Y_true = feature_engine_final(train_df)
model = lm.LinearRegression(fit_intercept=True)
model.fit(X, Y_true)
Y_pred = model.predict(X)
```


```python
preds_df = pd.DataFrame({'True Log Sale Price' : Y_true, 'Predicted Log Sale Price' : Y_pred, 
                         'True Sale Price' : np.e**Y_true, 'Predicted Sale Price' : np.e**Y_pred})
preds_df.head()
```

<br>

---
### Question 6a

Let's examine how our model performs on two halves of our data: `cheap_df`, which contains the rows of `preds_df` with prices below or equal to the median sale price, and `expensive_df`, which has rows of `preds_df` with true sale prices above the median. 

Take a moment to understand what is happening in the cell below, as it will also prove useful in `q6b`.  


```python
# Run the cell below to obtain the two subsets of data; no further action is needed.
min_Y_true, max_Y_true = np.round(np.min(Y_true), 1) , np.round(np.max(Y_true), 1)
median_Y_true = np.round(np.median(Y_true), 1)
cheap_df = preds_df[(preds_df['True Log Sale Price'] >= min_Y_true) & (preds_df['True Log Sale Price'] <= median_Y_true)]
expensive_df = preds_df[(preds_df['True Log Sale Price'] > median_Y_true) & (preds_df['True Log Sale Price'] <= max_Y_true)]

print(f'\nThe lower interval contains houses with true sale price ${np.round(np.e**min_Y_true)} to ${np.round(np.e**median_Y_true)}')
print(f'The higher interval contains houses with true sale price ${np.round(np.e**median_Y_true)} to ${np.round(np.e**max_Y_true)}\n')
```

**Compute the RMSE of your model's predictions of `Sale Price` (i.e., the exponentiated version of `Log Sale Price`) on `cheap_df` and `expensive_df` separately**. Assign these RMSE values to `rmse_cheap` and `rmse_expensive`, respectively.

Then, compute the proportion of houses in `cheap_df` and `expensive_df` for which the model overestimates `Sale Price`. Assign the proportions to `prop_overest_cheap` and `prop_overest_expensive`, respectively. 

- For example, if we were working with a dataset of 3 houses where the actual `Log Sale Price`s were [10, 11, 12] and the model predictions were [5, 15, 13], then the proportion of houses with overestimated values would be 2/3.

**Note:** When calculating `prop_overest_cheap` and `prop_overest_expensive`, you could use either `Log Sale Price` or `Sale Price`. Take a second to think through why this metric is unchanged under a log transformation.

**Note:** As mentioned before, even though it is not mathematically correct to compare the RMSE in sale price—since we trained our model using log sale price—it still provides some insight into the dataset and our model.


```python
rmse_cheap = rmse(cheap_df['True Sale Price'], cheap_df['Predicted Sale Price']) # SOLUTION
rmse_expensive = rmse(expensive_df['True Sale Price'], expensive_df['Predicted Sale Price']) # SOLUTION

prop_overest_cheap = np.count_nonzero(cheap_df['True Sale Price'] < cheap_df['Predicted Sale Price']) / cheap_df.shape[0] # SOLUTION
prop_overest_expensive = np.count_nonzero(expensive_df['True Sale Price'] < expensive_df['Predicted Sale Price']) / expensive_df.shape[0] # SOLUTION

print(f"The RMSE for properties with log sale prices in the interval {(min_Y_true, median_Y_true)} is {np.round(rmse_cheap)}")
print(f"The RMSE for properties with log sale prices in the interval {(median_Y_true, max_Y_true)} is {np.round(rmse_expensive)}\n")
print(f"The percentage of overestimated values for properties with log sale prices in the interval {(min_Y_true, median_Y_true)} is {np.round(100 * prop_overest_cheap, 2)}%")
print(f"The percentage of overestimated values for properties with log sale prices in the interval {(median_Y_true, max_Y_true)} is {np.round(100 * prop_overest_expensive, 2)}%")
```


```python
grader.check("q6a")
```

<br>

---
### Question 6b

The intervals we defined above are broad. Let's try and take a more fine-grained approach to understand how RMSE of sale price and proportion of houses overestimated vary across different intervals of `Log Sale Price`. 

The functions `rmse_interval` and `prop_overest_interval` compute the RMSE of **sale price (NOT log sale price)** and proportion of overestimated home prices for any interval of home prices, respectively. In the cell below, complete the implementation of these two function.

Pay close attention to the function descriptions, and feel free to reuse and modify the code you wrote in the previous part as needed.

**Note:** The autograder tests provided for each of the functions are **not** comprehensive as the outputs of the function are highly dependent on your model. Make sure that the values you obtain are interpretable and that the plots in 6c look appropriate.


```python
def rmse_interval(df, start, end):
    '''
    Given a design matrix X and response vector Y, computes the RMSE for a subset of values 
    wherein the corresponding Log Sale Price lies in the interval [start, end].

    Input: 
    df : pandas DataFrame with columns 'True Log Sale Price', 
        'Predicted Log Sale Price', 'True Sale Price', 'Predicted Sale Price'
    start : A float specifying the start of the interval (inclusive)
    end : A float specifying the end of the interval (inclusive)
    '''

    subset_df = df[(df['True Log Sale Price'] >= start) & (df['True Log Sale Price'] <= end)] # SOLUTION

    rmse_subset = rmse(subset_df['True Sale Price'], subset_df['Predicted Sale Price']) # SOLUTION
    return rmse_subset
    
def prop_overest_interval(df, start, end):
    '''
    Given a DataFrame df, computes prop_overest for a subset of values 
    wherein the corresponding Log Sale Price lies in the interval [start, end].

    Input: 
    df : pandas DataFrame with columns 'True Log Sale Price', 
        'Predicted Log Sale Price', 'True Sale Price', 'Predicted Sale Price'
    start : A float specifying the start of the interval (inclusive)
    end : A float specifying the end of the interval (inclusive)
    '''
    
    subset_df = df[(df['True Log Sale Price'] >= start) & (df['True Log Sale Price'] <= end)] # SOLUTION

    # DO NOT MODIFY THESE TWO LINES
    if subset_df.shape[0] == 0:
        return -1

    prop_subset = np.count_nonzero(subset_df['Predicted Log Sale Price'] > subset_df['True Log Sale Price']) / subset_df.shape[0] # SOLUTION
    return prop_subset
```


```python
grader.check("q6b")
```

<!-- BEGIN QUESTION -->

<br>

---
### Question 6c

Using the functions above, we can generate visualizations of how the RMSE of sale price and proportion of overestimated houses vary for different intervals:


```python
# RMSE plot
plt.figure(figsize = (8,5))
plt.subplot(1, 2, 1) 
rmses = []
for i in np.arange(8, 14, 0.5):
    rmses.append(rmse_interval(preds_df, i, i + 0.5))
plt.bar(x = np.arange(8.25, 14.25, 0.5), height = rmses, edgecolor = 'black', width = 0.5)
plt.title('RMSE of Sale Price For Different Intervals\n of Log Sale Price', fontsize = 10)
plt.xlabel('Log Sale Price')
plt.yticks(fontsize = 10)
plt.xticks(fontsize = 10)
plt.ylabel('RMSE')

# Overestimation plot  
plt.subplot(1, 2, 2)
props = []
for i in np.arange(8, 14, 0.5):
    props.append(prop_overest_interval(preds_df, i, i + 0.5) * 100) 
plt.bar(x = np.arange(8.25, 14.25, 0.5), height = props, edgecolor = 'black', width = 0.5)
plt.title('Percentage of House Values Overestimated \n for different intervals of Log Sale Price', fontsize = 10)
plt.xlabel('Log Sale Price')
plt.yticks(fontsize = 10)
plt.xticks(fontsize = 10)
plt.ylabel('Percentage of House Values\n that were Overestimated (%)')

plt.tight_layout()
plt.show()
```

Which of the two plots above would be more useful in ascertaining whether the assessments tended to result in progressive or regressive taxation? Provide a brief explanation to support your choice of plot.

Then, explain whether your chosen plot aligns more closely aligns with scenario C or scenario D from `q1b`: 

    C. An assessment process that systematically overvalues inexpensive properties and undervalues expensive properties.  
    D. An assessment process that systematically undervalues inexpensive properties and overvalues expensive properties.

*Your response should be approximately X to Y sentences.*

_Type your answer here, replacing this text._

**SOLUTION:** 
Answers may vary depending on the student's model but should be consistent with their plots. 

Students should pick the plot of the percentage of overestimated houses when picking between the two scenarios. If there is a downward trend in the proportion of house values overestimated, then that corresponds to inexpensive properties being overvalued and expensive properties being undervalued —— that is, scenario C. RMSE by construction only factors in the deviations from the true values but does not pay attention to the sign of deviations. When ascertaining the regressivity of taxation, therefore, RMSE would be a bad metric.

<!-- END QUESTION -->

<!-- BEGIN QUESTION -->

<br>

<hr style="border: 1px solid #fdb515;" />

## 🕵️ Question 7: Evaluating the Model in Context

<br>

---
## Question 7a

When evaluating your model, we used RMSE. In the context of estimating the value of houses, what does the residual mean for an individual homeowner? How does a positive or negative residual affect them in terms of property taxes? Discuss the cases where the residual is positive and negative separately.

*Your response should be approximate 2 to 4 sentences.*

_Type your answer here, replacing this text._

**SOLUTION:**

Note: There is no single solution; refer to the following solution as a sample answer.

In terms of assessing houses, the error is **the actual market value (or sale price) of a house compared to the CCAO's valuation**. If the error (observed - expected) is positive, this means **the property is being undervalued**, which will correspond to lower relative property taxes. If the error is negative, **the property is being overvalued**, corresponding to higher relative property taxes.

<!-- END QUESTION -->

In the case of the Cook County Assessor’s Office, Chief Data Officer Rob Ross states that fair property tax rates are contingent on whether property values are assessed accurately —— that they’re valued at what they’re worth, relative to properties with similar characteristics. This implies that having a more accurate model results in fairer assessments. The goal of the property assessment process for the CCAO, then, is to be as accurate as possible. 

When the use of algorithms and statistical modeling has real-world consequences, we often refer to the idea of fairness as a measurement of how socially responsible our work is. Fairness is incredibly multifaceted: Is a fair model one that minimizes loss - one that generates accurate results? Is it one that utilizes "unbiased" data? Or is fairness a broader goal that takes historical contexts into account?

These approaches to fairness are not mutually exclusive. If we look beyond error functions and technical measures of accuracy, we'd not only consider _individual_ cases of fairness but also what fairness —— and justice —— means to marginalized communities on a broader scale. We'd ask: What does it mean when homes in predominantly Black and Hispanic communities in Cook County are consistently overvalued, resulting in proportionally higher property taxes? When the white neighborhoods in Cook County are consistently undervalued, resulting in proportionally lower property taxes? 

Having "accurate" predictions doesn't necessarily address larger historical trends and inequities, and fairness in property assessments in taxes works beyond the CCAO's valuation model. Disassociating accurate predictions from a fair system is vital to approaching justice at multiple levels. Take Evanston, IL —— a suburb in Cook County —— as an example of housing equity beyond just improving a property valuation model: their City Council members [recently approved reparations for African American residents](https://www.usnews.com/news/health-news/articles/2021-03-23/chicago-suburb-approves-government-reparations-for-black-residents).


<!-- BEGIN QUESTION -->

<br>

---

## Question 7b

Reflecting back on your exploration in Questions 6 and 7a, in your own words, what makes a model's predictions of property values for tax assessment purposes "fair"? 

This question is open-ended and part of your answer may depend on your specific model; we are looking for thoughtfulness and engagement with the material, not correctness. 

**Hint:** Some guiding questions to reflect on as you answer the question above: What is the relationship between RMSE, accuracy, and fairness as you have defined it? Is a model with a low RMSE necessarily accurate? Is a model with a low RMSE necessarily "fair"? Is there any difference between your answers to the previous two questions? And if so, why?

*Your response should be approximate 1 to 2 paragraphs. Feel free to answer the questions in the hint to structure your answer.*

_Type your answer here, replacing this text._

**SOLUTION**: There is no single solution; the main point of this question is for students to share their own thoughts about their definition of fairness and the limitations that data scientists have in assessing fairness based on what they have learned from the CCAO case study. 

A potential solution could discuss that property assessments and taxes should be consistent and objective with the property itself and not the location of the property. 

<!-- END QUESTION -->

<!-- BEGIN QUESTION -->

<br>

<hr style="border: 1px solid #fdb515;" />

## 🕵️ Question 8: Finding Better Metrics For Our Model

<br>

---

## Question 8a

As discussed in Project A1, RMSE—while a widely used and powerful error metric introduced in earlier lectures—is not always the most appropriate choice when evaluating the *fairness* of a property appraisal system. In Question 7, you already encountered some of RMSE's limitations, particularly its tendency to disproportionately emphasize errors in high-priced properties due to the squaring of residuals.

In this question, rather than relying on RMSE, we will train and evaluate our model using another custom fairness metric you might have developed in Project A1. Specifically, we will examine the **Mean Absolute Percentage Error (MAPE)**, which measures the average error as a percentage of the true value. This allows us to better assess whether the model is making relatively fair predictions across different segments of the housing market.

In the code cells that follow, we’ll explore how MAPE varies across price ranges—comparing the model’s relative performance on inexpensive versus expensive housing. This helps identify whether the model systematically favors or disadvantages certain groups of properties based on their price.

**Note:** You'll notice that we’re no longer using `lm.LinearRegression()`, but instead have started using `minimize`. This is because `scikit-learn` does not allow customization of the loss function in their standard linear regression model. The approach shown below provides an equivalent way to train a linear regression model using a custom error metric.



```python
data = pd.read_csv("cook_county_train.csv", index_col='Unnamed: 0')
trainX, trainY = feature_engine_final(data) 
```


```python
# X is the design matrix (including bias column), y is the vector of true outputs, theta is the parameter vector
def mape(theta, X, y):
    y_pred = X @ theta  # compute predicted values using linear combination of features
    percentage_error = np.abs((y - y_pred) / y)  # calculate element-wise percentage errors
    return np.mean(percentage_error)  # return the MAPE
```


```python
from scipy.optimize import minimize

# Add bias (intercept) column to the design matrix
trainX_with_bias = np.column_stack([np.ones(trainX.shape[0]), trainX])

# Initialize parameter vector with zeros
theta_0 = np.zeros(trainX_with_bias.shape[1])

# Use scipy's minimize to find weights that minimize MAPE
res = minimize(mape, theta_0, args=(trainX_with_bias, trainY), method='BFGS')

# Optimal weights after training
theta_opt = res.x

theta_opt
```


```python
new_preds_df = pd.DataFrame({
    'True Log Sale Price'     : trainY,
    'Predicted Log Sale Price': trainX_with_bias @ theta_opt,
    'True Sale Price'         : np.e ** trainY,
    'Predicted Sale Price'    : np.e ** (trainX_with_bias @ theta_opt)
})

plt.figure(figsize=(8, 5))
plt.subplot(1, 2, 1)

mape_values = []
for i in np.arange(8, 14, 0.5):
    mape_values.append(mape_interval(new_preds_df, i, i + 0.5))

plt.bar(x=np.arange(8.25, 14.25, 0.5), height=mape_values, edgecolor='black', width=0.5)
plt.title('MAPE of Sale Price Across\n Log Sale Price Intervals', fontsize=10)
plt.xlabel('Log Sale Price')
plt.ylabel('Mean Absolute Percentage Error (MAPE)')
plt.xticks(fontsize=10)
plt.yticks(fontsize=10);
```

What can you infer from this graph using our new custom error metric?  Write your findings in the space below in three to five sentences. Consider addressing the following points:

- How does this metric differ from RMSE?  
- What is the purpose of this custom error function?  
- How does it relate to the idea of underpriced expensive housing mentioned in Question 6a?
- Why would this potentially be better than the RMSE in terms of the CCAO dataset?

_Type your answer here, replacing this text._

**Solution:** The graph shows how the Mean Absolute Percentage Error (MAPE) behaves across different ranges of log sale prices. Unlike RMSE, which penalizes larger absolute errors more heavily and is dominated by high-priced properties, MAPE evaluates errors as percentages, giving equal weight to homes regardless of price. This custom metric is designed to ensure that both low- and high-value properties contribute fairly to the overall error, which addresses concerns about systematic underpricing or overpricing in certain segments, such as the expensive housing mentioned in Question 6a. For the CCAO dataset, this is particularly useful because it reduces bias toward high-value homes and creates a more balanced model, where prediction quality is similar across all property values.

<!-- END QUESTION -->

---

## Question 8b (Bonus!!!)

**Note:** This question is not worth any points—it’s purely for those who are curious about applying their custom error metric to the CCAO dataset.

After seeing how the course staff implemented MAPE, you might want to test your own custom error metric and see how it performs on the dataset! We’ve implemented most of the code for you (similar to how MAPE was implemented above), and your only task is to complete the `your_custom_error_metric` and `your_custom_error_metric_interval` functions.  

To understand what’s expected, refer to the `mape` function in Question 7a and the `rmse_interval` function in Question 6b.


```python
def your_custom_error_metric(theta, X, y): # feel free to include more parameters
    ...
    # BEGIN SOLUTION NO PROMPT
    y_pred = X @ theta
    error = np.abs(y - y_pred)
    weights = y / np.mean(y)
    return np.mean(error * weights)
    # END SOLUTION
```


```python
def your_custom_error_metric_interval(df, start, end):
    ...
    # BEGIN SOLUTION NO PROMPT
    subset_df = df[(df['True Log Sale Price'] >= start) & (df['True Log Sale Price'] <= end)]
    actual = subset_df['True Log Sale Price']
    predicted = subset_df['Predicted Log Sale Price']
    weights = actual / np.mean(actual)
    error = np.abs(actual - predicted)
    return np.mean(error * weights)
    # END SOLUTION
```


```python
from scipy.optimize import minimize

trainX_with_bias = np.column_stack([np.ones(trainX.shape[0]), trainX])
theta_0 = np.zeros(trainX_with_bias.shape[1])
# if you adjusted the amount of parameters above, you would have to mofify the args paremeter as well
res = minimize(your_custom_error_metric, theta_0, args=(trainX_with_bias, trainY), method='BFGS')
theta_opt = res.x
```


```python
new_preds_df = pd.DataFrame({
    'True Log Sale Price'     : trainY,
    'Predicted Log Sale Price': trainX_with_bias @ theta_opt,
    'True Sale Price'         : np.e ** trainY,
    'Predicted Sale Price'    : np.e ** (trainX_with_bias @ theta_opt)
})

plt.figure(figsize=(8, 5))
plt.subplot(1, 2, 1)

your_values = []
for i in np.arange(8, 14, 0.5):
    your_values.append(your_custom_error_metric_interval(new_preds_df, i, i + 0.5))

plt.bar(x=np.arange(8.25, 14.25, 0.5), height=your_values, edgecolor='black', width=0.5)
plt.title('Custom Error Metric of Sale Price Across\n Log Sale Price Intervals', fontsize=10)
plt.xlabel('Log Sale Price')
plt.ylabel('Custom Error Metric')
plt.xticks(fontsize=10)
plt.yticks(fontsize=10);
```

As a final thought, how did your custom error metric perform? In what sense, if any, is it “fairer” than the RMSE metric?

<br/>
<hr style="border: 5px solid #003262;" />
<hr style="border: 1px solid #fdb515;" />

## Levi congratulate you on finishing Project A2!

<center><img src = "images/Levi.jpg" width = "270"> </center>

### Course Content Feedback

If you have any feedback about this assignment or about any of our other weekly, weekly assignments, lectures, or discussions, please fill out the [Course Content Feedback Form](https://forms.gle/UvyjAiuFyy8LrL516). Your input is valuable in helping us improve the quality and relevance of our content to better meet your needs and expectations!

### Submission Instructions

Below, you will see a cell. Running this cell will automatically generate a zip file with your autograded answers. Once you submit this file to the Project A2 Coding assignment on Pensieve, Pensieve will automatically submit a PDF file with your written answers to the Project A2 Written assignment. If you run into any issues when running this cell, feel free to check this [section](https://ds100.org/debugging-guide/autograder_/autograder_Pensieve.html#why-does-grader.exportrun_teststrue-fail-if-all-previous-tests-passed) in the Data 100 Debugging Guide.

If there are issues with automatically generating the PDF, you can try downloading the notebook as a PDF by clicking on `File -> Save and Export Notebook As... -> PDF`. If that doesn't work either, you can manually take screenshots of your answers to the manually graded questions and submit those. 

**Please make sure you submit the following to the right assignments:**

* **Project A2 Coding:** Submit the zip file generated by using the `grader.export()` cell provided below.
* **Project A2 Written:** Pensieve will automatically submit the PDF from the zip file submitted earlier. You do not need to submit anything to this assignment yourself, but *please check that the submission went through properly and that all plots rendered correctly*.
* **Project A2 Test Set Predictions:** Submit the CSV file generated in `q5f`.

**You are responsible for ensuring your submission follows our requirements and that everything was generated and submitted correctly. We will not be granting regrade requests nor extensions to submissions that don't follow instructions.** If you encounter any difficulties with submission, please don't hesitate to reach out to staff prior to the deadline. 

## Submission

Make sure you have run all cells in your notebook in order before running the cell below, so that all images/graphs appear in the output. The cell below will generate a zip file for you to submit. **Please save before exporting!**


```python
# Save your notebook first, then run this cell to export your submission.
grader.export(run_tests=True)
```

 
