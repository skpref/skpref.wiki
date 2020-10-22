# General returns of the predict functions
In skpref, there are several types of predict functions: predict and predict_task. Preference models would contain this as their predict and predict_proba respectively where the task_packer is a function that aggregates the predictions to the right level of the task. For example, using a classifier to predict a subset choice, the task_packer might return as part of the subset choice all examples that have a greater 0.5 probability of being chosen. Therefore, predict returns the same thing for each model type, for example, all pairwise comparison models should have the same output for predict, and predict_task returns the same thing for each task, for example, all subset choice tasks will have the same output from predict_task, regardless what model was fit (subset choice mode or not).
```python
def predict(self, df_comb: pd.DataFrame,
            df_i: pd.DataFrame = None, df_j: pd.DataFrame = None,
            merge_columns: List[str] = None) -> np.array:
    pass

def predict_task(self, task: PrefTask) -> np.array:
    predictions = self.predict(**self._prepare_data_for_prediction(task))
    return self.task_packer(predictions, type(task))
```
# What is returned by predict and predict_proba for each type of model?
The tasks we're trying to accommodate in skpref are full ranks, partial ranks, subset choice, discrete choice and pairwise comparisons, each of these will have its own type of model.
## predict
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

In Type 1 predictions should follow this format np.array([1,0]) and for type two they should be like this np.array(['Barcelona', 'Manchester']).
However, it's not only numpy arrays that we can use here we can also use the SubsetPosetVector which is a special way of storing data in skpref.
The SubsetPosetVector would contain the following options:

```python
>>> print(my_predicted_subset_poset_vector.top_input_data)
np.array([np.array(['Barcelona']), np.array(['Manchester'])
>>> print(my_predicted_subset_poset_vector.boot_input_data)
np.array([np.array(['Ferencváros']), np.array(['PSG'])
```

One added benefit of the SubsetPosetVector would be that it would already contain the ability to make reductions. For example into pairwise comparisons or into classifiers. It would be therefore quite clean if we had the aggregator in the SubsetPosetVector also, rather than in the predictive model or task, which is where we were currently thinking of keeping it.

|          | SubsetPosetVector | numpy array |
|----------|-------------------|-------------|
| **Pros** |Easier to align return types across different predictors | Established way of returning this kind of data |
| **Cons** |Extra work needed when trying to melt into a DataFrame | Melts perfectly into DataFrame |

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

## predict_proba
Some functions will predict a probability distribution over several potential outcomes. The way this is done in scikit-learn is that the model object contains a classes_ attribute which stores all the different outcomes that can happen, then it returns a numpy array that has the shape of (number of samples, number of classes_). We could mimic this behaviour, however, it might cause some disconnect between predict and predict_proba. The first will return a SubsetPosetVector, whereas the second would return a numpy array of floats.

If we follow scikit-learn architecture here we would be looking at something like this for the pairwise comparison example:
```python
>>> my_bt.predict_proba()
np.array([0.01, 0.5], [0.99, 0.5])
>>> my_bt.classes_
[0, 1]
```
This works quite well up to discrete choice, however, for subset choices this gets a little less clear. Take our subset choice example earlier where the alternatives for each choice were {A, B, C}. All the possible permutations of a subset choice are nullset, {A}, {B}, {C}, {A, B}, {A, C}, {B, C}, {A, B, C}. These could be returned as numpy arrays for classes_, but perhaps storing these as SubsetPosetVectors is cleaner, especially in the case where there are lots of alternatives, the output of classes_ can get very messy. Instead, it could be a list or an array of ![powerset_permutations] where A is total distinct alternatives in the data SubsetPosetVectors.

# What is returned by predict_task for each type of task?

[powerset_permutations] http://chart.apis.google.com/chart?cht=tx&chl=2^{#A}