# House Price Prediction

A Flask application that estimates house prices from property attributes using a saved regression model and preprocessing scalers.

## Features

- Collect 11 property attributes through a web form.
- Apply the saved MinMax and StandardScaler transformations.
- Display a predicted price.
- Explore the modeling workflow in the included Jupyter notebook.

Inputs include bedrooms, bathrooms, living and lot area, floors, waterfront, view, condition, grade, and neighboring living/lot area.

## Run locally

```bash
git clone https://github.com/VENKATESH7569/HOUSE-PRICE-PREDCTION.git
cd HOUSE-PRICE-PREDCTION
python -m venv .venv
```

Activate the environment, then run:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open [localhost:5000](http://localhost:5000). Run from the repository root so the application can locate its model files.

## Repository guide

| File | Purpose |
| --- | --- |
| [app.py](app.py) | Flask routes, input handling, preprocessing, and prediction |
| [HOUSE PRICE PREDICTION.ipynb](HOUSE%20PRICE%20PREDICTION.ipynb) | Modeling notebook |
| `model.pkl` | Saved prediction model |
| `minmaxscaler.pkl`, `standardscaler.pkl` | Preprocessing artifacts |
| `templates/`, `static/` | Web interface |

## Limitations

Saved scikit-learn artifacts may require the package versions used during training. Predictions reflect the training data and are not independently validated property valuations. The application has not been deployment-tested as part of this documentation update.
