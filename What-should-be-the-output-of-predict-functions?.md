# General returns of the predict functions
In skpref, there are several types of predict functions: predict and predict_task. Preference models would contain this as their predict and predict_proba respectively where the task_packer is a function that aggregates the predictions to the right level of the task. For example, using a classifier to predict a subset choice, the task_packer might return as a choice all examples that have a greater 0.5 probability of being chosen. Therefore, predict returns the same thing for each model type, for example, all pairwise comparison models should have the same output for predict, and predict_task returns the same thing for each task, for example, all subset choice tasks will have the same output from predict_task, regardless what model was fit (subset choice mode or not).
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

In Type 1 predictions should follow this format np.array([1,0]) and for type two they should be like this np.array(['Barcelona', 'Manchester']). Why should this be a numpy array instead of a SubsetPosetVector (which is a special way of storing data in skpref)?

|          | SubsetPosetVector | numpy array |
|----------|-------------------|-------------|
| **Pros** |Easier to align return types | Established way of returning this kind of data |
| **Cons** |Extra work needed when trying to melt into a DataFrame | Melts perfectly into DataFrame |

# What is returned by predict_task for each type of task?