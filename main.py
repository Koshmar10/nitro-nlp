import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr
import math
import seaborn as sns
from wordfreq import zipf_frequency
import pyphen

dic = pyphen.Pyphen(lang='ro')


def eval_metric(y_true, preds):
    y_true = y_true.astype(float)
    preds = preds.astype(float)
    r2 = r2_score(y_true, preds, sample_weight=None, force_finite=True)
    r2 = max(0, r2)
    pears = pearsonr(y_true, preds)[0]
    if np.isnan(pears):
        pears = 0.0
    pears = np.abs(pears)
    return 100 * (pears + r2) / 2

def build_features(df):
    df = df.copy()
    df['zipf_frequency'] = df['word'].str.lower().apply(lambda w: zipf_frequency(w, 'ro'))
    df['n_syllables'] = df['word'].apply(lambda w: len(dic.positions(w)) + 1)
    df['word_length'] = df['word'].apply(len)
    df['prior_occurrences'] = df.groupby(['participant_id', 'word']).cumcount()
    df['prev_word_length'] = df.groupby(['participant_id', 'text'])['word_length'].shift(1)
    df['next_word_length'] = df.groupby(['participant_id', 'text'])['word_length'].shift(-1)
    df['prev_zipf'] = df.groupby(['participant_id', 'text'])['zipf_frequency'].shift(1)
    return df

df = build_features(pd.read_csv("data/train_data.csv"))
test_data = build_features(pd.read_csv("data/test_data.csv"))
strong_features = ['word_length', 'zipf_frequency', 'n_syllables',
                   'prior_occurrences', 'prev_word_length', 'next_word_length', 'prev_zipf']


X = df[strong_features]
y = df['answer']

# X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1)
model.fit(X, y)

y_pred = model.predict(test_data[strong_features].fillna(0))

output_df = pd.DataFrame({'subtaskID': 1, 'datapointID': test_data['datapointID'], 'answer': np.round(y_pred).astype(int)})
output_df.to_csv("output.csv", index=False)
