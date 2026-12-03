"""Test modules that use scikit-learn as a reference are skipped where it is not
installed (the NumPy-only CI job); every other test runs."""
import importlib.util

collect_ignore = []
if importlib.util.find_spec("sklearn") is None:
    collect_ignore += ["test_api.py", "test_cross.py", "test_ensemble.py", "test_pyconformal.py", "test_scores.py",
                       "test_venn_abers.py"]
