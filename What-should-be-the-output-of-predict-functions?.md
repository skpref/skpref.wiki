# General returns of the predict functions
In skpref, there are several types of predict functions: predict and predict_task. The relationship between these is such that there is a task_packer function that aggregates the predictions to the right level of the task. For example, when using a classifier to predict a subset choice, the task_packer might return as part of the subset choice all examples that have a greater 0.5 probability of being chosen. Therefore, predict returns the same format for each model type, for example, all pairwise comparison models should have the same output for predict, and predict_task returns the same thing for each task, for example, all subset choice tasks will have the same output from predict_task, regardless of whether a reduced model was fit, such as pairwise comparisons would be in this case.

The interaction between these functions in the parent object looks like this.

```python
def predict(self, df_comb: pd.DataFrame,
            df_i: pd.DataFrame = None, df_j: pd.DataFrame = None,
            merge_columns: List[str] = None) -> np.array:
    pass

def predict_task(self, task: PrefTask) -> np.array:
    predictions = self.predict(**self._prepare_data_for_prediction(task))
    return self.task_packer(predictions, type(task))
```

Here we want to discuss whether these should return numpy arrays or a PosetType. We will use specific examples thinking about SubsetPosetType and PosetType. This is written under the assumption that the reader understands the hierarchy of relations that can be expressed over alternatives that follow this order: fully ranked alternatives, partially ranked alternatives, subset choice, discrete choice, pairwise comparisons and classifiers. This concept will not be explained here, but we will write other documentation that will cover this, in the meantime feel free to ask István about this.

# What is returned by predict and predict_proba for each type of model?
## The predict method
### Pairwise comparisons
For pairwise comparisons, the input of the data contains one of two types.

Type 1:
|team 1 | team 2| team 1 won |
|-------|-------|------------|
|Barcelona |Ferencváros|1 |
|PSG    |Manchester|0|

Type 2:
|team 1 | team 2| winner |
|-------|-------|------------|
|Barcelona |Ferencváros|Barcelona |
|PSG    | Manchester| Manchester |

If we were to return numpy arrays as outputs from this method, in Type 1 predictions should follow this format np.array([1,0]) and for type two they should be like this np.array(['Barcelona', 'Manchester']).
However, it's not only numpy arrays that we can use here we can also use the SubsetPosetVector which is a special way of storing data in skpref.
The SubsetPosetVector would contain the following options:

```python
>>> print(my_predicted_subset_poset_vector.top_input_data)
np.array([np.array(['Barcelona']), np.array(['Manchester'])
>>> print(my_predicted_subset_poset_vector.boot_input_data)
np.array([np.array(['Ferencváros']), np.array(['PSG'])
```

One added benefit of the SubsetPosetVector would be that it would already contain the ability to make reductions. This property can come in handy if we are thinking about using stacking where the next layers stacked are reductions.

### Discrete choice
Discrete choice data would look like this in general:
| alternatives | chosen alternative |
|--------------|--------------------|
|{A, B, C}     | A |
|{A, B, C}     | B |

Again both options exist here.

### Subset choice
| alternatives | chosen alternative |
|--------------|--------------------|
|{A, B, C}     | {A, B} |
|{A, B, C}     | {B} |

A numpy array would return perhaps `np.array([np.array['A','B'], np.array(['B'])])` but we will have this in `my_predicted_subset_poset_vector.top_input_data` as well as the rejections `my_predicted_subset_poset_vector.boot_input_data = np.array([np.array['C'], np.array(['A', 'C'])])`

If we have a results wrapper that melts into a DataFrame as Marcus suggested, it would be easy enough to query the `SubsetPosetVector.top_input_data` in most cases, with some extra work for the special case of the pairwise comparison models where not an alternative name is returned but a 1/0 flag that corresponds to a specific alternative being chosen.

### Partially ordered alternatives
This is the case where using numpy arrays would really break down. Partially ordered results might look like this:

| alternatives | partial orders |
|--------------|--------------------|
|{A, B, C}     | {A:1, B:1, C:2} |
|{A, B, C}     | {A:1, B:2, C:2} |

In this case the prediction would have to contain at least two arrays one with the alternative and one with the rank, or perhaps it can output only the rank and the alternatives can be queried by an attribute of the model similar to classes_ in scikit-learn classifiers, a little more on this in the next section. However outputting a PosetVector would contain all this information and in general might be a lot cleaner and avoid confusion later on.

## predict_proba
Some functions will predict a probability distribution over several potential outcomes. The way this is done in scikit-learn is that the model object contains a classes_ attribute which stores all the different outcomes that can happen, then it returns a numpy array that has the shape of (number of samples, number of classes_). We could mimic this behaviour, however, it might cause some disconnect between predict and predict_proba. The first will return a SubsetPosetVector, whereas the second would return a numpy array of floats.

If we follow scikit-learn architecture here we would be looking at something like this for the pairwise comparison example:
```python
>>> my_bt.predict_proba()
np.array([0.01, 0.5], [0.99, 0.5])
>>> my_bt.classes_
[0, 1]
```
This works quite well up to discrete choice, however, for subset choices this gets a little less clear. Take our subset choice example earlier where the alternatives for each choice were {A, B, C}. All the possible permutations of a subset choice are null set, {A}, {B}, {C}, {A, B}, {A, C}, {B, C}, {A, B, C}. These could be returned as numpy arrays for classes_, but perhaps storing these as SubsetPosetVectors is cleaner, especially in the case where there are lots of alternatives, the output of classes_ can get very messy. Instead, it could be a list or an array of ![powerset_permutations] SubsetPosetVectors where A is total distinct alternatives in the data and |A| is the number of elements in A. When there are lots of different alternatives this will "blow up" quickly either way for it to be looked at in a "neat" way, however having SubsetPosetVectors in classes_ will retain it's "neatness" a little longer since it is one element for any subset inside the classes_ array.

What would it look like if predict_proba() returned an array of SubsetPosetVectors? At the very least we would have to give SubsetPosetVector a probability attribute, to denote what the probabilities are. It would also be very inefficient since we'd have to repeat the same SubsetPosetVector many times.

The problem with this set up is that for certain preference models such as subset choices, we would face very large vectors stored because the possible permutations ![powerset_permutations], and for fully ranked models it is ![rank_permutations]. Computing all of these in case one of them is needed is cumbersome. The best way would be to create an object, similar to [scipy stats discrete random variables](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rv_discrete.html) with a pmf() method that when queried for a specific outcome returns the probability of that happening. I would also recommend the following methods:
- top: to predict the top x most likely outcomes and their probabilities
- bottom: same as top but the lowest x most likely outcomes.

```python
def predict_proba_task(task) -> skpref.rv_discrete:
   ...

# after a model under the object name my_bt has been fit
# after a task object called my_task_test has been created
predicted_probabilities = my_bt.predict_proba_task(my_task_test)
predicted_probabilities.pmf(SubsetPosetVector(top = ['A', 'B', 'C'], boot = ['X','Y']))
"""
returns a vector of float probability of choosing ['A', 'B', 'C'] from ['A', 'B', 'C', 'X', 'Y']
for each entry in my_task_test
A list can be fed in to return for several probabilities
This would return a vector of 2xnumber of obs in my_task_test
"""
predicted_probabilities.pmf([
    SubsetPosetVector(top = ['A', 'B', 'C'], boot = ['X','Y']),
    SubsetPosetVector(top = ['A'], boot = ['X'])
])
```
This may seem more complex at the start, but it might not be computationally feasible to otherwise have a way to predict proba for fully ranked models or subset choices where there are a lot of alternatives.

# What is returned by predict_task for each type of task?
Each predictor has a task_packer which knows how to interpret results for different tasks. These are currently defined as below.

This function could return also PosetType, SubsetPosetVector for anything that is subset selection or less and BagPosetType or OrderPosetType in ranked or partial ranked cases.

# Summary
|          | PosetVector | numpy array |
|----------|-------------------|-------------|
| **Pros** |+ Easier to align return types across different predictors <br> + Makes stacking easier <br> + Less complex with higher order relations| + Established way of returning this kind of data <br> + Melts perfectly into DataFrame  |
| **Cons** |- Extra work needed when trying to melt into a DataFrame | - Can get very complex with higher order relations than discrete choice |

[powerset_permutations]: https://chart.apis.google.com/chart?cht=tx&chl=2^{|A|}
[rank_permutations]: https://chart.apis.google.com/chart?cht=tx&chl=|A|!
[scipy_stats_rv_discrete]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rv_discrete.html