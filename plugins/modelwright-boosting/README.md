# modelwright-boosting

A Modelwright plugin with **gradient boosted trees for tables**: XGBoost and LightGBM classifiers and regressors, in Model
Studio's palette under "Classical ML". They train, evaluate and deploy like the scikit-learn estimators there.

The platform has gradient boosting of its own (scikit-learn's), so try that first; these two are often faster on large
tables. A stop during training takes effect when the fit has finished.

These were part of the platform before this plugin (the extra `boosting`) and keep their ids, so graphs and models that
use them work as before once it is installed.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-boosting      # keep the other extras you use in the same command
```
