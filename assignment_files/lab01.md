# ASSIGNMENT CONFIG
export_cell:
    pdf: false
files:
    - derivative.png
generate:
    plugins:
        - otter_pensieve.PensieveOtterPlugin
requirements: ../../requirements.txt
overwrite_requirements: true
run_tests: false
template_pdf: false
solutions_pdf: false
python_version: 3.11
# Lab 01
Welcome to the first lab of Data 100! This lab is meant to help you familiarize yourself with JupyterHub, review Python and `NumPy`, and introduce you to `matplotlib`, a Python visualization library. 

To receive credit for a lab, answer all questions correctly and submit before the deadline.

You must submit this assignment to Pensieve by the on-time deadline, Thursday, June 26th, 11:59 PM PT. Please read the syllabus for the Slip Day policy. As a reminder, slip days are **not** applicable on labs. **We strongly encourage you to plan to submit your work to Pensieve several hours before the stated deadline.** This way, you will have ample time to contact staff for submission support. 

## Lab Walk-Through
In addition to the lab notebook, we have also released a prerecorded walk-through video of the lab. We encourage you to reference this video as you work through the lab. Run the cell below to display the video.

**Note:** This video is recorded in Spring 2022. There may be slight inconsistencies between the version you are viewing and the version used in the recording, but content is identical.


```python
from IPython.display import YouTubeVideo
YouTubeVideo("PS7lPZUnNBo", list = 'PLQCcNQgUcDfrhStFqvgpvLNhOS43bnSQq', listType = 'playlist')
```

### Collaboration Policy

Data science is a collaborative activity. While you may talk with others about the labs, we ask that you **write your solutions individually**. If you do discuss the assignments with others please **include their names** below. (It's a good way to learn your classmates' names too!)

**Collaborators**: *list collaborators here*

### Discussion 1 Mini-lecture

In Data 100, discussions will not reserve time to host mini-lectures. Instead, we will release a set of pre-recorded mini-lectures that supplement the concepts introduced in lecture. The week after a mini-lecture is released, the topics will be covered in discussion. Thus, it is important to watch these mini-lectures **before** attending the discussion section you are assigned to. Discussion 1 mini-lecture is attached below.


```python
YouTubeVideo("qXR-x19KT5w", list = 'PLQCcNQgUcDfplNp0itu2QqVjoDE9u5iow')
```

<br/><br/>
<hr style="border: 5px solid #003262;" />
<hr style="border: 1px solid #fdb515;" />

## Part 1: Jupyter Tips


### Viewing Documentation

To output the documentation for a function, use the `help` function.


```python
help(print)
```

You can also use Jupyter to view function documentation inside your notebook. The function must already be defined in the kernel for this to work.

Below, click your mouse anywhere on the `print` block below and use `Shift` + `Tab` to view the function's documentation. 


```python
print('Welcome to Data 100.')
```

### Importing Libraries and Magic Commands

In Data 100, we will be using common Python libraries to help us process data. By convention, we import all libraries at the very top of the notebook. There are also a set of standard aliases that are used to shorten the library names. Below are some of the libraries that you may encounter throughout the course, along with their respective aliases.


```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
plt.style.use('fivethirtyeight')
%matplotlib inline
```

`%matplotlib inline` is a [Jupyter magic command](https://ipython.readthedocs.io/en/stable/interactive/magics.html) that configures the notebook so that `matplotlib` displays any plots that you draw directly in the notebook rather than to a file, allowing you to view the plots upon executing your code. (Note: In practice, this is no longer necessary, but we're showing it to you now anyway.)

Another useful magic command is `%%time`, which times the execution of that cell. You can use this by writing it as the first line of a cell. (Note that `%%` is used for *cell magic commands* that apply to the entire cell, whereas `%` is used for *line magic commands* that only apply to a single line.)


```python
%%time
lst = []
for i in range(100):
    lst.append(i)
```

### Keyboard Shortcuts

Even if you are familiar with Jupyter, we strongly encourage you to become proficient with keyboard shortcuts (this will save you time in the future). To learn about keyboard shortcuts, go to **Help --> Keyboard Shortcuts** in the menu above. 

Here are a few that we like:
1. `Ctrl` + `Return` (or `Cmd` + `Return` on Mac): *Evaluate the current cell*
1. `Shift` + `Return`: *Evaluate the current cell and move to the next*
1. `Ctrl` + `/` (or `Cmd` + `/` on Mac): *Comment or uncomment the selected code at once*
1. `ESC` : *command mode* (may need to press before using any of the commands below when working in a cell)
    1. `a` : *create a cell above*
    1. `b` : *create a cell below*
    1. `dd` : *delete a cell*
    1. `z` : *undo the last cell operation*
    1. `m` : *convert a cell to markdown*
    1. `y` : *convert a cell to code*

### Running Cells

Aside from keyboard shortcuts (specifically `Shift` + `Return`), you can also run a single cell by clicking the **Run** button in the top left corner of your notebook. If you hover over the button, you will also find some other options that allow you to run multiple cells. Specifically, the **Run All Above Selected Cell** option is particularly useful for situations wherein you have restarted your notebook and need to run all the cells up until the question you were working on in a lab/homework. 

<br><br>

<hr style="border: 1px solid #fdb515;" />

## Part 2: Prerequisites

It's time to answer some review questions. Each question has a response cell directly below it. Most response cells are followed by a test cell that runs automated tests to check your work. Please don't delete questions, response cells, or test cells. You won't get credit for your work if you do.

If you have extra content in a response cell, such as an example call to a function you're implementing, that's fine. Also, feel free to add cells between the question cells and test cells (or the next cell, for questions without test cases). Any extra cells you add will be considered part of your submission. Finally, when you finish an assignment, make sure to "restart and run all cells" to ensure everything works properly. 

Note that for labs, on-time submissions that pass all the test cases will receive full credit. However, for homeworks, test cells don't always confirm that your response is correct. They are meant to give you some useful feedback, but it's your responsibility to ensure your response answers the question correctly. There may be other tests that we run when scoring your notebooks. We **strongly recommend** that you check your solutions yourself rather than just relying on the test cells.

### Python

Python is the main programming language we'll use in the course. We expect that you've taken CS 61A, Data 8, or an equivalent class, so we will not be covering general Python syntax. If any of the following exercises are challenging (or if you would like to refresh your Python knowledge), please review one or more of the following materials.

- **[Python Tutorial](https://docs.python.org/3.11/tutorial/)**: Introduction to Python from the creators of Python.
- **[Composing Programs Chapter 1](https://www.composingprograms.com/pages/11-getting-started.html)**: This is more of an introduction to programming with Python.
- **[Advanced Crash Course](http://cs231n.github.io/python-numpy-tutorial/)**: A fast crash course which assumes some programming background.

### `NumPy`

`NumPy` is the numerical computing module introduced in Data 8, which is a prerequisite for this course. Here's a quick recap of `NumPy`. For more review, read the following materials.

- **[NumPy Quick Start Tutorial](https://numpy.org/doc/stable/user/quickstart.html)**
- **[DS100 NumPy Review](http://ds100.org/fa17/assets/notebooks/numpy/Numpy_Review.html)**
- **[Stanford CS231n NumPy Tutorial](http://cs231n.github.io/python-numpy-tutorial/#numpy)**
- **[The Data 8 Textbook Chapter on NumPy](https://www.inferentialthinking.com/chapters/05/1/Arrays)**
# BEGIN QUESTION
name: q1
points: 1
<br/><br/>

---

### Question 1

The core of `NumPy` is the array. Like Python lists, arrays store data; however, they store data in a more efficient manner. In many cases, this allows for faster computation and data manipulation.

In Data 8, we used `make_array` from the `datascience` module, but that's not the most typical way. Instead, use `np.array` to create an array. It takes a sequence, such as a list or range. 

Below, create an array `arr` containing the values 1, 2, 3, 4, and 5 (in that order).
# BEGIN SOLUTION

```python
arr = np.array([1, 2, 3, 4, 5]) # SOLUTION
arr
```
# END SOLUTION# BEGIN TESTS

```python
type(arr) is np.ndarray
```


```python
all(arr == np.array(np.array([1, 2, 3, 4, 5])))
```
# END TESTS# END QUESTION
In addition to values in the array, we can access attributes such as shape and data type. A full list of attributes can be found [here](https://docs.scipy.org/doc/numpy-1.15.0/reference/arrays.ndarray.html#array-attributes).


```python
arr[3]
```


```python
arr[2:4]
```


```python
arr.shape
```


```python
arr.dtype
```

Arrays, unlike Python lists, cannot store items of different data types.


```python
# A regular Python list can store items of different data types
[1, '3']
```


```python
# Arrays will convert everything to the same data type
np.array([1, '3'])
```


```python
# Another example of array type conversion
np.array([5, 8.3])
```

Arrays are also useful in performing *vectorized operations*. Given two or more arrays of equal length, arithmetic will perform element-wise computations across the arrays. 

For example, observe the following:


```python
# Python list addition will concatenate the two lists
[1, 2, 3] + [4, 5, 6]
```


```python
# NumPy array addition will add them element-wise
np.array([1, 2, 3]) + np.array([4, 5, 6])
```
# BEGIN QUESTION
name: q2a
points: 1
### Question 2

<br/><br/>

---

#### Question 2a

Write a function `summation` that evaluates the following summation for $n \geq 1$:

$$\sum_{i=1}^{n} i^3 + 3 i^2$$

**Note**: You should not use `for` loops in your solution. Check the [NumPy documentation](https://numpy.org/doc/1.23/reference/index.html). If you're stuck, try a search engine! Searching the web for examples of how to use modules is very common in data science. You may find `np.arange` helpful for this question!
# BEGIN SOLUTION

```python
def summation(n):
    """Compute the summation i^3 + 3 * i^2 for 1 <= i <= n."""
    # BEGIN SOLUTION
    if n < 1: # Not strictly necessary, but a check to make sure n is a positive number
        raise ValueError("n must be greater than or equal to 1")
    return sum((np.arange(1, n + 1) ** 3) + (3 * np.arange(1, n + 1) ** 2))
    # END SOLUTION
```
# END SOLUTION# BEGIN TESTS

```python
bool(summation(1) == 4)
```


```python
bool(summation(2) == 24)
```


```python
bool(summation(100) == 26517550)
```
# END TESTS# END QUESTION# BEGIN QUESTION
name: q2b
points: 1
<br/><br/>

---

### Question 2b

Write a function `elementwise_array_sum` that computes the square of each value in `list_1`, the cube of each value in `list_2`, then returns a `Numpy` array containing the element-wise sum of these results. Assume that `list_1` and `list_2` have the same number of elements, do not use for loops.

The input parameters will both be **Python lists**, so you may need to convert the lists into arrays before performing your operations. The output should be a **`NumPy` array.**
# BEGIN SOLUTION

```python
def elementwise_array_sum(list_1, list_2):
    """Compute x^2 + y^3 for each x, y in list_1, list_2. 
    
    Assume list_1 and list_2 have the same length.
    
    Return a NumPy array.
    """
    assert len(list_1) == len(list_2), "both args must have the same number of elements"
    # BEGIN SOLUTION
    # Solution 1
    return np.square(list_1) + np.power(list_2, 3)
    # Solution 2
    return np.array(list_1) ** 2 + np.array(list_2) ** 3
    # END SOLUTION
```
# END SOLUTION# BEGIN TESTS

```python
all(elementwise_array_sum([], []) == np.array([]))
```


```python
all(elementwise_array_sum([1], [1]) == np.array([2]))
```


```python
all(elementwise_array_sum([-1], [1]) == np.array([2]))
```


```python
all(elementwise_array_sum([1], [-1]) == np.array([0]))
```


```python
all(elementwise_array_sum([1, 2, 3], [1, 2, 3]) == np.array([ 2, 12, 36]))
```


```python
all(elementwise_array_sum([1, 5, 2], [3, 6, 6]) == np.array([ 28, 241, 220]))
```


```python
type(elementwise_array_sum([], [])) is np.ndarray
```
# END TESTS# END QUESTION
You might have been told that Python is slow, but array arithmetic is carried out very fast, even for large arrays. Below is an implementation of the above code that does not use `NumPy` arrays.


```python
def elementwise_list_sum(list_1, list_2):
    """Compute x^2 + y^3 for each x, y in list_1, list_2. 
    
    Assume list_1 and list_2 have the same length.
    """

    return [x ** 2 + y ** 3 for x, y in zip(list_1, list_2)]
```

For ten numbers, `elementwise_list_sum` and `elementwise_array_sum` both take a similar amount of time.


```python
sample_list_1 = list(range(10))
sample_array_1 = np.arange(10)
```


```python
%%time
elementwise_list_sum(sample_list_1, sample_list_1)
```


```python
%%time
elementwise_array_sum(sample_array_1, sample_array_1)
```

The time difference seems negligible for a list/array of size 10; depending on your setup, you may even observe that `elementwise_list_sum` executes faster than `elementwise_array_sum`! However, we will commonly be working with much larger datasets:


```python
sample_list_2 = list(range(100000))
sample_array_2 = np.arange(100000)
```


```python
%%time
elementwise_list_sum(sample_list_2, sample_list_2)
# The semicolon hides the output
; 
```


```python
%%time
elementwise_array_sum(sample_array_2, sample_array_2)
# The semicolon hides the output
; 
```

With the larger dataset, we see that using `NumPy` results in code that executes over 50 times faster! Throughout this course (and in the real world), you will find that writing efficient code will be important; arrays and vectorized operations are the most common way of making Python programs run quickly.
# BEGIN QUESTION
name: q2c
points: 1
<br/><br/>

---

### Question 2c
Recall the formula for population variance below:

$$\sigma^2 = \frac{\sum_{i=1}^N (x_i - \mu)^2}{N}$$

Complete the functions below to compute the population variance of `population`, an array of numbers. For this question, **do not use the built-in `NumPy` functions `np.var` and `np.mean`.** Again, avoid using `for` loops! For a refresher on what variance is, feel free to read up on it in the Data 8 Textbook [here](https://inferentialthinking.com/chapters/14/2/Variability.html)!
# BEGIN SOLUTION

```python
def mean(population):
    """
    Returns the mean of population (mu)
    
    Keyword arguments:
    population -- a numpy array of numbers
    """
    # Calculate the mean of a population
    return sum(population) / len(population) # SOLUTION

def variance(population):
    """
    Returns the variance of population (sigma squared)
    
    Keyword arguments:
    population -- a numpy array of numbers
    """
    # Calculate the variance of a population
    # BEGIN SOLUTION
    m = mean(population)
    return sum((population - m) ** 2) / len(population)
    # END SOLUTION
```
# END SOLUTION# BEGIN TESTS

```python
population_0 = np.random.randn(100)
bool(np.isclose(mean(population_0), np.mean(population_0), atol=1e-6))
```


```python
population_1 = 3 * np.random.randn(100) + 5
bool(np.isclose(mean(population_1), np.mean(population_1), atol=1e-6))
```


```python
population_0 = np.random.randn(100)
bool(np.isclose(variance(population_0), np.var(population_0), atol=1e-6))
```


```python
population_1 = 3 * np.random.randn(100) + 5
bool(np.isclose(variance(population_1), np.var(population_1), atol=1e-6))
```
# END TESTS# END QUESTION# BEGIN QUESTION
name: q2d
points: 1
<br/><br/>

---

### Question 2d

Below we have generated a random array `random_arr`. Assign `valid_values` to an array containing all values $x$ in `random_arr` such that $2x^4 > 1$.

**Note**: You should not use `for` loops in your solution. Instead, look at  `NumPy`'s documentation on [Boolean Indexing](https://numpy.org/doc/stable/user/basics.indexing.html#boolean-array-indexing). Documentation can be very intimidating at first glance, but don't worry, that's completely okay, one of the goals of this class is to build familiarity with reading the documentation of data science tools. Ask for help if needed, we're always there for you!
# BEGIN SOLUTION

```python
np.random.seed(42)
random_arr = np.random.rand(60)
valid_values = random_arr[(2 * random_arr ** 4 > 1)] # SOLUTION
valid_values
```
# END SOLUTION# BEGIN TESTS

```python
len(valid_values) == 10
```


```python
np.allclose(valid_values, [0.95071431, 0.86617615, 0.96990985, 0.94888554, 0.96563203,
       0.9093204 , 0.96958463, 0.93949894, 0.89482735, 0.92187424])
```
# END TESTS# END QUESTION
<br><br>

<hr style="border: 1px solid #fdb515;" />

## Part 3: Plotting
Here we explore plotting using `matplotlib` and `NumPy`.

### Question 3 ###


Consider the function $f(x) = x^2$ for $-\infty < x < \infty$.
# BEGIN QUESTION
name: q3a
<br/><br/>

---

### Question 3a
Find the equation of the tangent line to $f$ at $x = 0$.

Type your solution, such that it looks like the serif font used to display the math expressions in the sentences above. 

You can double click the question cell itself and type your answer in there, or alternatively you can click the question cell, then click the + button in the top right to create a new cell below it. Make sure that cell is in "Markdown" mode. You can also do this using keyboard shortcuts.

**HINT**: You can double click any text cell to see the raw Markdown syntax. If you choose to use LaTeX, our Latex tips guide is linked [here](https://ds100.org/sp22/resources/assets/hw/latex_tips.pdf), but by no means do you _need_ to use it.
# BEGIN SOLUTION
**SOLUTION:**

Just by visualizing the graph of $f$ you can see this is the horizontal line $y = 0$.
# END SOLUTION# END QUESTION# BEGIN QUESTION
name: q3b
<br/><br/>

---

### Question 3b

Find the equation of the tangent line to $f$ at $x = 8$. 

You can double click the question cell itself and type your answer in there, or alternatively you can click the question cell, then click the + button in the top right to create a new cell below it. Make sure that cell is in "Markdown" mode. You can also do this using keyboard shortcuts.
# BEGIN SOLUTION
**SOLUTION:**

The tangent line passes through $(8, f(8))$ and has slope $\frac{d}{dx}f(x) = 2x$ evaluated at $x=8$. So its equation is $y - 64 = 16(x - 8)$ which is $y = 16x - 64$.
# END SOLUTION# END QUESTION# BEGIN QUESTION
name: q3c
<br/><br/>

---

### Question 3c

Write code to plot the function $f$, the tangent line at $x=8$, and the tangent line at $x=0$.

Set the range of the x-axis to (-15, 15) and the range of the y-axis to (-100, 300) and the figure size to (5,5).

Here is some documentation that may be helpful: [`np.linspace(..)`](https://numpy.org/doc/stable/reference/generated/numpy.linspace.html)

Your resulting plot should look like this (it's okay if the colors in your plot don't match with ours, as long as they're all different colors):

<img src="derivative.png" align="center"/>

You should use the `plt.plot` function to plot lines. You may find the following functions useful (click on them to read about their documentation!):

- [`plt.plot(..)`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.plot.html)
- [`plt.figure(figsize=..)`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.figure.html)
- [`plt.ylim(..)`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.ylim.html)
- [`plt.axhline(..)`](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.axhline.html)
# BEGIN SOLUTION

```python
def f(x):
    return x ** 2 # SOLUTION
    
def f_deriv(x):
    return 2 * x # SOLUTION

def plot(f, f_deriv):
    # Hint: Use np.linspace()
    x = np.linspace(-15, 15, 100) # SOLUTION
    # BEGIN SOLUTION
    plt.figure(figsize = (5, 5))
    plt.plot(x, f(x))
    plt.plot(x, np.zeros(x.shape[0]))
    plt.plot(x, f_deriv(8) * (x - 8) + f(8))
    
    plt.xlim(-15, 15)
    plt.ylim(-100, 300)
    
    plt.title("function f and tangent lines")
    plt.xlabel("x")
    plt.ylabel("y")
    # END SOLUTION

plot(f, f_deriv)
```
# END SOLUTION# END QUESTION
<br/><br/>

---

### Question 4 (Ungraded)

Data science is a rapidly expanding field and no degree program can hope to teach you everything that will be helpful to you as a data scientist. So it's important that you become familiar with looking up documentation and learning how to read it. 

Below is a section of code that plots a three-dimensional "wireframe" plot. You'll see what that means when you draw it. Replace each `# Your answer here` with a description of what the line above does, what the arguments being passed in are, and how the arguments are used in the function. For example,

```
np.arange(2, 5, 0.2)
# This returns an array of numbers from 2 to 5 with an interval size of 0.2
```

**Hint:** The `Shift` + `Tab` tip from earlier in the notebook may help here. Remember that objects must be defined in order for the documentation shortcut to work; for example, all of the documentation will show for method calls from `np` since we've already executed `import numpy as np`. However, since `z` is not yet defined in the kernel, `z.reshape(x.shape)` will not show documentation until you run the line `z = np.cos(squared)`.


```python
from mpl_toolkits.mplot3d import axes3d

u = np.linspace(1.5 * np.pi, -1.5 * np.pi, 100)
# Your answer here
[x, y] = np.meshgrid(u, u)
# Your answer here
squared = np.sqrt(x.flatten() ** 2 + y.flatten() ** 2)
z = np.cos(squared)
# Your answer here
z = z.reshape(x.shape)
# Your answer here

fig = plt.figure(figsize = (6, 6))
ax = fig.add_subplot(111, projection = '3d')
# Your answer here
ax.plot_wireframe(x, y, z, rstride = 5, cstride = 5, lw = 2)
# Your answer here
ax.view_init(elev = 60, azim = 25)
# Your answer here
plt.savefig("figure1.png")
# Your answer here
```

<br/><br/>

---

### Question 5 (Ungraded)

Do you think a hotdog is a sandwich?  
Tell us what you think in the following Markdown cell. :)

Answer:

<br/><br/>
<hr style="border: 5px solid #003262;" />
<hr style="border: 1px solid #fdb515;" />

## Congratulations! You have finished Lab 1!

### Course Content Feedback

If you have any feedback about this assignment or about any of our other weekly, weekly assignments, lectures, or discussions, please fill out the [Course Content Feedback Form](https://docs.google.com/forms/d/e/1FAIpQLSdA3LRTeJo_yrnecYTxq2NcwCO2iMxOgTnMAhCIO3tfQshQOw/viewform?usp=sharing&ouid=114302218778549035958). Your input is valuable in helping us improve the quality and relevance of our content to better meet your needs and expectations!

### Submission Instructions

Below, you will see a cell. Running this cell will automatically generate a zip file with your autograded answers. Submit this file to the Lab 01 assignment on Pensieve. If you run into any issues when running this cell, feel free to check this [section](https://ds100.org/debugging-guide/autograder_gradescope/autograder_gradescope.html#why-does-grader.exportrun_teststrue-fail-if-all-previous-tests-passed) in the Data 100 Debugging Guide.
