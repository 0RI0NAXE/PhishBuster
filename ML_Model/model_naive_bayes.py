# model_naive_bayes.py
# this is the second model i am training for comparison with random forest
# i am using complement naive bayes with the same pipeline as random forest
# same dataset, same features, same smote, same selectkbest - only the classifier is different
# this makes the comparison fair between all three models
# make sure phishing_email.csv is in the same folder before running this
# after this is done, run model_logistic_regression.py

import pandas as pd
import numpy as np
import re
import nltk
import joblib
import warnings

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.feature_selection import SelectKBest, chi2
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.sparse import hstack, csr_matrix

warnings.filterwarnings('ignore')

nltk.download('stopwords', quiet=True)


# -------------------------------------------------------
# STEP 1 - TEXT CLEANING
# exact same function as random forest
# keeping it the same so the comparison is fair
# -------------------------------------------------------

def clean_text(text):
    if isinstance(text, float):
        text = str(text)

    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', ' URL ', text)
    text = re.sub(r'\S+@\S+', ' EMAIL ', text)
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s\.\?\!]', ' ', text)
    text = ' '.join(text.split())

    return text


# -------------------------------------------------------
# STEP 2 - EXTRACT 29 HANDCRAFTED FEATURES
# exact same features as random forest
# same features means the comparison between models is fair
# -------------------------------------------------------

def extract_features(text):
    features = {}

    features['char_count']      = len(text)
    features['word_count']      = len(text.split())
    features['avg_word_length'] = features['char_count'] / max(features['word_count'], 1)

    features['num_questions']    = text.count('?')
    features['num_exclamations'] = text.count('!')

    features['num_uppercase']   = sum(1 for c in text if c.isupper())
    features['uppercase_ratio'] = features['num_uppercase'] / max(len(text), 1)

    features['num_urls']   = text.count(' URL ')
    features['num_emails'] = text.count(' EMAIL ')

    phishing_keywords = [
        'urgent', 'immediate', 'verify', 'password', 'account',
        'login', 'click', 'suspended', 'security', 'bank',
        'update', 'confirm', 'winner', 'prize', 'free',
        'limited', 'offer', 'guaranteed', 'risk', 'alert'
    ]

    for keyword in phishing_keywords:
        features['has_' + keyword] = int(keyword in text)

    return features


# -------------------------------------------------------
# STEP 3 - LOAD AND PREPARE DATASET
# same as random forest, load csv and extract features
# -------------------------------------------------------

def load_data(file_path):
    print("loading dataset...")

    encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252']
    df = None

    for enc in encodings:
        try:
            df = pd.read_csv(file_path, encoding=enc)
            print("loaded with " + enc + " encoding")
            break
        except UnicodeDecodeError:
            continue

    if df is None:
        raise ValueError("could not load the file, check the path and encoding")

    text_col  = 'text_combined' if 'text_combined' in df.columns else df.columns[0]
    label_col = 'label'         if 'label'         in df.columns else df.columns[1]

    print("dataset shape: " + str(df.shape))
    print("text column: "   + text_col)
    print("label column: "  + label_col)

    print("cleaning text...")
    df['cleaned_text'] = df[text_col].apply(clean_text)
    df = df[df['cleaned_text'].str.strip() != '']

    print("extracting features...")
    features_df = pd.DataFrame(df['cleaned_text'].apply(extract_features).tolist())

    X_text     = df['cleaned_text']
    X_features = features_df
    y          = df[label_col].astype(int)

    print("total emails: " + str(len(X_text)))
    print("phishing: "     + str((y == 1).sum()) + "  safe: " + str((y == 0).sum()))

    return X_text, X_features, y


# -------------------------------------------------------
# STEP 4 - TRAIN NAIVE BAYES MODEL
# same pipeline as random forest
# tfidf + handcrafted features + smote + selectkbest
# the only thing different is the classifier at the end
#
# important note about naive bayes:
# naive bayes requires all feature values to be non-negative
# after smote interpolation some values can become slightly negative
# so i clip all negative values to 0 before using selectkbest and naive bayes
# i also use sublinear_tf=False for the tfidf because sublinear scaling
# can sometimes produce values that cause issues with naive bayes
# -------------------------------------------------------

def train_naive_bayes(X_text, X_features, y):
    print("\nstarting naive bayes training")
    print("=" * 50)

    # split data same way as random forest
    # same random state 42 and same test size 0.2 so comparison is fair
    print("step 1 - splitting data")
    X_text_train, X_text_test, X_feat_train, X_feat_test, y_train, y_test = train_test_split(
        X_text, X_features, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("train size: " + str(len(X_text_train)))
    print("test size: "  + str(len(X_text_test)))

    # tfidf vectorizer - same settings as random forest except sublinear_tf is False
    # naive bayes needs non-negative values so sublinear_tf=False is safer here
    print("\nstep 2 - tfidf vectorisation")
    vectorizer = TfidfVectorizer(
        max_features=8000,
        stop_words=stopwords.words('english'),
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.95,
        sublinear_tf=False
    )

    X_train_tfidf = vectorizer.fit_transform(X_text_train)
    X_test_tfidf  = vectorizer.transform(X_text_test)

    # combine tfidf with the 29 handcrafted features
    print("\nstep 3 - combining tfidf and handcrafted features")
    X_train_combined = hstack([X_train_tfidf, csr_matrix(X_feat_train.values.astype(float))])
    X_test_combined  = hstack([X_test_tfidf,  csr_matrix(X_feat_test.values.astype(float))])

    print("combined train shape: " + str(X_train_combined.shape))

    # apply smote to balance the classes
    # same settings as random forest for fair comparison
    print("\nstep 4 - applying smote")
    print("before smote - class 0: " + str((y_train == 0).sum()) + " class 1: " + str((y_train == 1).sum()))

    smote = SMOTE(random_state=42, sampling_strategy='auto')
    X_resampled, y_resampled = smote.fit_resample(X_train_combined, y_train)

    print("after smote  - class 0: " + str((y_resampled == 0).sum()) + " class 1: " + str((y_resampled == 1).sum()))

    # clip negative values to 0 before selectkbest and naive bayes
    # this is needed because naive bayes and chi2 require non-negative features
    # smote interpolation can sometimes create tiny negative values
    print("\nstep 5 - clipping negative values for naive bayes compatibility")
    X_resampled     = X_resampled.tocsr()
    X_resampled.data = np.clip(X_resampled.data, 0, None)

    X_test_combined      = X_test_combined.tocsr()
    X_test_combined.data = np.clip(X_test_combined.data, 0, None)

    print("clipping done")

    # selectkbest to pick the top 5000 features
    # same as random forest
    print("\nstep 6 - selecting best 5000 features")
    selector = SelectKBest(chi2, k=5000)

    X_train_selected = selector.fit_transform(X_resampled, y_resampled)
    X_test_selected  = selector.transform(X_test_combined)

    print("selected train shape: " + str(X_train_selected.shape))
    print("selected test shape: "  + str(X_test_selected.shape))

    # train the complement naive bayes model
    # i use ComplementNB instead of MultinomialNB because it handles
    # the combination of tfidf and handcrafted features better
    # alpha=1.0 is the standard laplace smoothing value
    print("\nstep 7 - training complement naive bayes")
    nb_model = ComplementNB(alpha=1.0)
    nb_model.fit(X_train_selected, y_resampled)
    print("training done")

    # evaluate on test set
    print("\nstep 8 - evaluating model")
    y_pred       = nb_model.predict(X_test_selected)
    y_pred_proba = nb_model.predict_proba(X_test_selected)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    f1       = f1_score(y_test, y_pred)
    roc_auc  = roc_auc_score(y_test, y_pred_proba)

    print("\nresults:")
    print("accuracy : " + str(round(accuracy * 100, 2)) + "%")
    print("f1 score : " + str(round(f1, 4)))
    print("roc auc  : " + str(round(roc_auc, 4)))

    print("\nclassification report:")
    print(classification_report(y_test, y_pred, target_names=['Safe', 'Phishing']))

    cm = confusion_matrix(y_test, y_pred)
    print("confusion matrix:")
    print("             Predicted")
    print("              Safe    Phishing")
    print("Actual Safe   " + str(cm[0, 0]) + "      " + str(cm[0, 1]))
    print("Actual Phish  " + str(cm[1, 0]) + "      " + str(cm[1, 1]))

    # cross validation using same pipeline
    print("\nstep 9 - running 3 fold cross validation")

    # build full combined feature matrix for cross validation
    X_all_tfidf    = vectorizer.transform(X_text)
    X_all_combined = hstack([X_all_tfidf, csr_matrix(X_features.values.astype(float))])
    X_all_clipped  = X_all_combined.tocsr()
    X_all_clipped.data = np.clip(X_all_clipped.data, 0, None)

    cv_pipeline = ImbPipeline([
        ('smote',    SMOTE(random_state=42)),
        ('selector', SelectKBest(chi2, k=5000)),
        ('nb',       ComplementNB(alpha=1.0))
    ])

    cv        = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_scores = cross_val_score(cv_pipeline, X_all_clipped, y, cv=cv, scoring='f1', n_jobs=-1)

    print("cv f1 scores: " + str(cv_scores))
    print("mean cv f1 : " + str(round(cv_scores.mean(), 4)) + " +/- " + str(round(cv_scores.std() * 2, 4)))

    return nb_model, vectorizer, selector, accuracy, f1, roc_auc, cv_scores, X_features


# -------------------------------------------------------
# STEP 5 - SAVE MODEL FILES
# save the pkl files so the api can load this model
# -------------------------------------------------------

def save_model(model, vectorizer, selector, X_features, accuracy, f1, roc_auc, cv_scores):
    print("\nsaving model files")
    print("-" * 40)

    joblib.dump(model,     'naive_bayes_model.pkl')
    joblib.dump(vectorizer,'naive_bayes_vectorizer.pkl')
    joblib.dump(selector,  'naive_bayes_selector.pkl')

    # save feature names for reference
    feature_names    = list(vectorizer.get_feature_names_out()) + list(X_features.columns)
    selected_indices = selector.get_support(indices=True)
    selected_names   = [feature_names[i] for i in selected_indices]
    joblib.dump(selected_names, 'naive_bayes_feature_names.pkl')

    metadata = {
        'model_name'      : 'Naive Bayes',
        'model_type'      : 'ComplementNB',
        'accuracy'        : round(accuracy, 4),
        'f1_score'        : round(f1, 4),
        'roc_auc'         : round(roc_auc, 4),
        'cv_f1_mean'      : round(cv_scores.mean(), 4),
        'cv_f1_std'       : round(cv_scores.std(), 4),
        'dataset_size'    : 82484,
        'training_date'   : pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'features'        : 'TF-IDF (8000, sublinear_tf=False) + 29 handcrafted + SMOTE + SelectKBest (5000)',
        'note'            : 'sublinear_tf set to False and negatives clipped to 0 for NB compatibility'
    }

    joblib.dump(metadata, 'naive_bayes_metadata.pkl')

    print("naive_bayes_model.pkl         saved")
    print("naive_bayes_vectorizer.pkl    saved")
    print("naive_bayes_selector.pkl      saved")
    print("naive_bayes_feature_names.pkl saved")
    print("naive_bayes_metadata.pkl      saved")


# -------------------------------------------------------
# MAIN
# -------------------------------------------------------

def main():
    print("naive bayes training script")
    print("=" * 50)

    data_path = 'phishing_email.csv'

    try:
        # load the data
        X_text, X_features, y = load_data(data_path)

        # train the model
        nb_model, vectorizer, selector, accuracy, f1, roc_auc, cv_scores, X_features = train_naive_bayes(
            X_text, X_features, y
        )

        # save the model files
        save_model(nb_model, vectorizer, selector, X_features, accuracy, f1, roc_auc, cv_scores)

        print("\ntraining complete")
        print("accuracy : " + str(round(accuracy * 100, 2)) + "%")
        print("f1 score : " + str(round(f1, 4)))
        print("roc auc  : " + str(round(roc_auc, 4)))

        # next step after this
        print("\ndone. next step: run model_logistic_regression.py")

    except Exception as e:
        print("error: " + str(e))
        import traceback
        traceback.print_exc()
        print("\ntroubleshooting:")
        print("1. make sure phishing_email.csv is in the same folder")
        print("2. make sure imbalanced-learn is installed: pip install imbalanced-learn")
        print("3. make sure scikit-learn is up to date: pip install --upgrade scikit-learn")


if __name__ == "__main__":
    main()