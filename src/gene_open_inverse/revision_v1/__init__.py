"""Revision analyses: the controls, baselines and robustness checks of the paper's Appendix G.

Nothing here edits a frozen module. Each analysis reruns a frozen code path first and gates on
reproducing its recorded number before it reports a changed one.

``grouped_fit`` is the one correction to the method itself: it replaces the ridge penalty
selection of ``four_context_v1.predictors``, cutting folds over gene identities rather than row
indices and refitting the response basis inside each fold. ``four_context_v1.predictors.fit`` uses
it by default and takes ``selection="frozen"`` for the original selection. On the published pools
the selected penalty is unchanged.

Identifier strings that read ``VCDESIGN_REBUTTAL_*`` are frozen and deliberately not renamed:
several of them seed the masking and validation-split hashes, so a new name would silently change
which candidates are masked and which rows are held out.
"""
