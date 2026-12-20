"""Non-learned knowledge baselines that score candidates without any measured response.

``string_knn`` averages the measured responses of a candidate's nearest STRING neighbours; it is
the strongest baseline in the paper and, on single-gene targets, it ranks above the learned effect
map. ``hybrid`` routes each candidate by whether its own response is available, so a library of
mixed availability can use retrieval where it is possible and transfer where it is not.
"""
