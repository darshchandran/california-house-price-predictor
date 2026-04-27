# House Price Predictor

Real estate pricing always felt like a black box to me, how does anyone actually arrive at a number? Given a set of features about a house and its neighbourhood, can a model predict what it should sell for?

---

## What it does

Takes housing features as input — location, size, age, area income and outputs a **predicted sale price**.

```
Input:
  Median area income:  6.5 (in tens of thousands)
  House age:           15 years
  Average rooms:       6
  Average bedrooms:    1.2
  Population:          1200
  Latitude:            37.85
  Longitude:           -122.25

Output: Predicted Price → $312,800
```

---

## Why I built it

After doing a classification project (sentiment analysis), I wanted to tackle regression, a completely different type of ML problem where the output isn't a category but a continuous number. House pricing made sense because the dataset is clean, the features are intuitive, and you can actually verify whether the predictions feel realistic.

---

## Dataset

**California Housing Dataset** — derived from the 1990 US Census.  
~20,000 records covering housing blocks across California.  
Available directly via Scikit-learn: `sklearn.datasets.fetch_california_housing()`

---

## Tech Stack

- **Python 3.11**
- **Pandas** — data loading and manipulation
- **NumPy** — numerical operations and feature engineering
- **Scikit-learn** — Random Forest, train-test split, scaling, evaluation
- **Matplotlib / Seaborn** — EDA visualizations, correlation heatmap, feature importance
- **Jupyter Notebook** — development environment

---

## How it works

### 1. Load & Explore (EDA)
Loaded the dataset, checked for missing values, looked at distributions and basic stats. Plotted a correlation heatmap to see which features actually move with price.

### 2. Feature Engineering
Created a couple of new columns that are more meaningful than the raw ones:
- `rooms_per_household` = avg rooms / households
- `bedrooms_per_room` = avg bedrooms / avg rooms
- `population_per_household` = population / households

These small additions noticeably improved model performance.

### 3. Train-Test Split & Scaling
80/20 split. Applied StandardScaler to normalize features — important because income (in tens of thousands) and latitude (small decimal) are on very different scales.

### 4. Train the model
Used **Random Forest Regressor** — an ensemble of 100 decision trees that each independently predict a price. The final output is the average across all trees. More trees = more stable predictions.

### 5. Evaluate
Measured error using RMSE (how far off in dollars, on average) and R² (how much of the price variation the model explains).

### 6. Feature Importance
Plotted which features the Random Forest relied on most. Median income of the area turned out to be by far the strongest predictor — more than house size or age.

---

## Results

| Metric | Value |
|--------|-------|
| R² Score | 0.81 |
| RMSE | ~$48,300 |
| Training Accuracy | 97.2% |

The model explains 81% of price variation — solid for a baseline with no hyperparameter tuning.

**Feature Importance (top 3):**
```
Median Income          ████████████████  52%
Latitude               █████             16%
Longitude              ████              13%
Rooms per Household    ███               10%
...
```

---

## How to run it

```bash
# Clone the repo
git clone https://github.com/yourusername/house-price-predictor.git
cd house-price-predictor

# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn jupyter

# Launch the notebook
jupyter notebook house_price_predictor.ipynb
```

No external dataset download needed — the California Housing dataset loads directly from Scikit-learn.

---

## Project structure

```
house-price-predictor/
│
├── house_price_predictor.ipynb    # Main notebook — run this
├── requirements.txt
└── README.md
```

---

## What I learned

- Difference between regression and classification problems
- How Random Forests work and why they outperform single decision trees
- Feature engineering — creating better inputs rather than just tuning the model
- RMSE vs R² — two different lenses to evaluate a regression model
- Why feature scaling matters and when to apply it

---

## What's next

- Try XGBoost and compare against Random Forest
- Add hyperparameter tuning using GridSearchCV
- Build a Streamlit app where you input house details and get a predicted price live
- Test on a more recent housing dataset to see if the patterns hold
