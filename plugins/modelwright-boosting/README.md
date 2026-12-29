# modelwright-boosting

A Modelwright plugin with **gradient boosted trees for tables**: XGBoost and LightGBM classifiers and regressors, in Model
Studio's palette under "Classical ML". They train, evaluate and deploy like the scikit-learn estimators there.

The platform has gradient boosting of its own (scikit-learn's), so try that first; these two are often faster on large
tables. A stop during training takes effect when the fit has finished.

LightGBM has a known vulnerability without a fixed release (CVE-2026-92786): computing SHAP values on a crafted model
file. Modelwright does not compute them and loads only models it trained itself. Do not do it by hand with a LightGBM
model file from someone else.

These were part of the platform before this plugin (the extra `boosting`) and keep their ids, so graphs and models that
use them work as before once it is installed.

## Install

On the Plugins screen, under "Available to install", or by hand:

```bash
cd backend && uv sync --extra cpu --extra plugin-boosting      # keep the other extras you use in the same command
```
