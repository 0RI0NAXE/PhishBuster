# model_random_forest.py
# this is the main model for my final year project
# i am using random forest with smote for class balancing
# make sure the dataset file phishing_email.csv is in the same folder before running this
# after this is done, run model_naive_bayes.py and model_logistic_regression.py for comparison

import pandas as pd
import numpy as np
import re
import nltk
import joblib
import warnings

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from scipy.sparse import hstack
from collections import Counter

warnings.filterwarnings('ignore')

# download the nltk packages needed for stopwords
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)


# -------------------------------------------------------
# STEP 1 - TEXT CLEANING FUNCTION
# clean the raw email text before extracting features
# remove urls, emails, html tags, special characters
# -------------------------------------------------------

def clean_text(text):
    # handle cases where text is a float or nan
    if isinstance(text, float):
        text = str(text)

    # convert to lowercase first
    text = text.lower()

    # replace urls with a token word so the model knows a link was there
    text = re.sub(r'http\S+|www\S+|https\S+', ' URL ', text)

    # replace email addresses with a token
    text = re.sub(r'\S+@\S+', ' EMAIL ', text)

    # remove html tags from email body
    text = re.sub(r'<.*?>', ' ', text)

    # remove special characters but keep full stops question marks and exclamation marks
    text = re.sub(r'[^a-zA-Z\s\.\?\!]', ' ', text)

    # remove extra spaces
    text = ' '.join(text.split())

    return text


# -------------------------------------------------------
# STEP 2 - EXTRACT 29 HANDCRAFTED FEATURES
# these are extra features i created manually
# they capture the behaviour of phishing emails
# things like url count uppercase ratio and urgency keywords
# -------------------------------------------------------

def extract_features(text):
    features = {}

    # basic length features
    features['char_count']      = len(text)
    features['word_count']      = len(text.split())
    features['avg_word_length'] = features['char_count'] / max(features['word_count'], 1)

    # punctuation features
    features['num_questions']    = text.count('?')
    features['num_exclamations'] = text.count('!')

    # uppercase features, phishing emails tend to use a lot of caps
    features['num_uppercase']   = sum(1 for c in text if c.isupper())
    features['uppercase_ratio'] = features['num_uppercase'] / max(len(text), 1)

    # count how many url and email tokens appear after cleaning
    features['num_urls']   = text.count(' URL ')
    features['num_emails'] = text.count(' EMAIL ')

    # check for common phishing keywords, returns 1 if found 0 if not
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
# STEP 3 - LOAD AND PREPARE THE DATASET
# load the csv file, clean the text, extract features
# returns the text, features, and labels ready for training
# -------------------------------------------------------

def load_data(file_path):
    print("loading dataset from " + file_path)

    # try different encodings in case the csv has encoding issues
    encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252']
    df = None

    for enc in encodings:
        try:
            df = pd.read_csv(file_path, encoding=enc)
            print("loaded successfully using " + enc + " encoding")
            break
        except UnicodeDecodeError:
            continue

    if df is None:
        raise ValueError("could not load the csv file, check the file path and encoding")

    print("dataset shape: " + str(df.shape))
    print("columns: " + str(df.columns.tolist()))

    # find the text and label columns
    text_col  = 'text_combined' if 'text_combined' in df.columns else df.columns[0]
    label_col = 'label'         if 'label'         in df.columns else df.columns[1]

    print("using text column: " + text_col)
    print("using label column: " + label_col)

    # clean all the email text
    print("cleaning text...")
    df['cleaned_text'] = df[text_col].apply(clean_text)

    # remove any rows where the cleaned text is empty
    df = df[df['cleaned_text'].str.strip() != '']

    # extract the 29 handcrafted features for every email
    print("extracting handcrafted features...")
    features_df = pd.DataFrame(df['cleaned_text'].apply(extract_features).tolist())

    X_text     = df['cleaned_text']
    X_features = features_df
    y          = df[label_col].astype(int)

    print("total emails after cleaning: " + str(len(X_text)))
    print("class distribution:")
    print(y.value_counts())
    print("phishing ratio: " + str(round(y.mean() * 100, 2)) + "%")
    print("extracted " + str(X_features.shape[1]) + " handcrafted features")

    return X_text, X_features, y


# -------------------------------------------------------
# STEP 4 - KEYWORD ANALYSIS
# just to understand the dataset better before training
# shows which words appear most in phishing vs safe emails
# -------------------------------------------------------

def analyze_keywords(X_text, y):
    print("\nkeyword analysis")
    print("-" * 40)

    phishing_texts = X_text[y == 1]
    safe_texts     = X_text[y == 0]

    def top_words(texts, n):
        all_words = ' '.join(texts).split()
        freq = Counter(all_words)
        return freq.most_common(n)

    print("top 15 words in phishing emails:")
    for word, count in top_words(phishing_texts, 15):
        print("  " + word + ": " + str(count))

    print("\ntop 15 words in safe emails:")
    for word, count in top_words(safe_texts, 15):
        print("  " + word + ": " + str(count))

    # find words that appear more in phishing than safe
    phishing_word_count = Counter(' '.join(phishing_texts).split())
    safe_word_count     = Counter(' '.join(safe_texts).split())

    phishing_ratio = {}
    all_words      = set(list(phishing_word_count.keys()) + list(safe_word_count.keys()))

    for word in all_words:
        if word not in stopwords.words('english') and len(word) > 2:
            p = phishing_word_count.get(word, 0)
            s = safe_word_count.get(word, 0)
            total = p + s
            if total > 100:
                ratio = p / max(total, 1)
                if ratio > 0.6:
                    phishing_ratio[word] = ratio

    print("\nwords most associated with phishing:")
    for word, ratio in sorted(phishing_ratio.items(), key=lambda x: x[1], reverse=True)[:15]:
        p = phishing_word_count.get(word, 0)
        s = safe_word_count.get(word, 0)
        print("  " + word + ": " + str(round(ratio * 100, 1)) + "% phishing (" + str(p) + " phishing, " + str(s) + " safe)")


# -------------------------------------------------------
# STEP 5 - TRAIN THE RANDOM FOREST MODEL
# this is the main training function
# steps: split data, tfidf, combine features, smote, selectkbest, train, evaluate
# -------------------------------------------------------

def train_random_forest(X_text, X_features, y):
    print("\nstarting random forest training")
    print("=" * 50)

    # split into train and test sets, 80% train 20% test
    # stratify keeps the class ratio the same in both sets
    # random state 42 so results are reproducible
    print("step 1 - splitting data into train and test")
    X_text_train, X_text_test, X_feat_train, X_feat_test, y_train, y_test = train_test_split(
        X_text, X_features, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("train size: " + str(len(X_text_train)))
    print("test size: "  + str(len(X_text_test)))
    print("train class distribution: " + str(pd.Series(y_train).value_counts().to_dict()))

    # create the tfidf vectorizer
    # 8000 features, bigrams, sublinear tf scaling
    # min_df 5 means word must appear in at least 5 emails
    # max_df 0.95 means ignore words that appear in more than 95% of emails
    print("\nstep 2 - converting text to tfidf features")
    vectorizer = TfidfVectorizer(
        max_features=8000,
        stop_words=stopwords.words('english'),
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.95,
        sublinear_tf=True
    )

    X_text_train_tfidf = vectorizer.fit_transform(X_text_train)
    X_text_test_tfidf  = vectorizer.transform(X_text_test)

    # convert handcrafted features to array format
    X_feat_train_arr = X_feat_train.values.astype(float)
    X_feat_test_arr  = X_feat_test.values.astype(float)

    # combine tfidf and handcrafted features into one matrix
    X_train_combined = hstack([X_text_train_tfidf, X_feat_train_arr])
    X_test_combined  = hstack([X_text_test_tfidf,  X_feat_test_arr])

    print("combined feature shape train: " + str(X_train_combined.shape))
    print("combined feature shape test: "  + str(X_test_combined.shape))

    # apply smote to balance the classes in the training set
    # smote generates synthetic samples for the minority class
    # only applied to training data, never to test data
    print("\nstep 3 - applying smote to balance classes")
    print("before smote - class 0: " + str((y_train == 0).sum()) + " class 1: " + str((y_train == 1).sum()))

    smote = SMOTE(random_state=42, sampling_strategy='auto')
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_combined, y_train)

    print("after smote  - class 0: " + str((y_train_resampled == 0).sum()) + " class 1: " + str((y_train_resampled == 1).sum()))

    # selectkbest selects the top 5000 most relevant features
    # chi2 test measures how much each feature is associated with the label
    # this reduces noise and speeds up training
    print("\nstep 4 - selecting best 5000 features using chi2")
    k        = min(5000, X_train_resampled.shape[1])
    selector = SelectKBest(chi2, k=k)

    X_train_selected = selector.fit_transform(X_train_resampled, y_train_resampled)
    X_test_selected  = selector.transform(X_test_combined)

    print("features selected: " + str(k))
    print("selected train shape: " + str(X_train_selected.shape))
    print("selected test shape: "  + str(X_test_selected.shape))

    # train the random forest classifier
    # 200 trees, max depth 25, balanced class weight
    # n_jobs -1 means use all cpu cores for faster training
    print("\nstep 5 - training random forest classifier")
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=25,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        bootstrap=True,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced_subsample'
    )

    rf_model.fit(X_train_selected, y_train_resampled)
    print("training done")

    # evaluate the model on the test set
    print("\nstep 6 - evaluating model performance")
    y_pred       = rf_model.predict(X_test_selected)
    y_pred_proba = rf_model.predict_proba(X_test_selected)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    f1       = f1_score(y_test, y_pred)
    roc_auc  = roc_auc_score(y_test, y_pred_proba)

    print("\nresults:")
    print("accuracy : " + str(round(accuracy * 100, 2)) + "%")
    print("f1 score : " + str(round(f1, 4)))
    print("roc auc  : " + str(round(roc_auc, 4)))

    print("\nclassification report:")
    print(classification_report(y_test, y_pred, target_names=['Safe', 'Phishing']))

    # confusion matrix shows true positives false positives etc
    cm = confusion_matrix(y_test, y_pred)
    print("confusion matrix:")
    print("             Predicted")
    print("              Safe    Phishing")
    print("Actual Safe   " + str(cm[0, 0]) + "      " + str(cm[0, 1]))
    print("Actual Phish  " + str(cm[1, 0]) + "      " + str(cm[1, 1]))

    # cross validation to check if the model is stable across different data splits
    # using 3 folds to save time, random state 42 for reproducibility
    print("\nstep 7 - running 3 fold cross validation")
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    cv_pipeline = Pipeline([
        ('selector',   SelectKBest(chi2, k=5000)),
        ('classifier', RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            random_state=42,
            n_jobs=-1
        ))
    ])

    # prepare the full dataset for cross validation
    X_cv     = hstack([vectorizer.transform(X_text), X_features.values.astype(float)])
    cv_scores = cross_val_score(cv_pipeline, X_cv, y, cv=cv, scoring='f1', n_jobs=-1)

    print("cv f1 scores: " + str(cv_scores))
    print("mean cv f1 : " + str(round(cv_scores.mean(), 4)) + " +/- " + str(round(cv_scores.std() * 2, 4)))

    # feature importance shows which features the model relied on most
    print("\nstep 8 - checking feature importance")
    importances = rf_model.feature_importances_

    feature_names    = list(vectorizer.get_feature_names_out()) + list(X_features.columns)
    selected_indices = selector.get_support(indices=True)
    selected_names   = [feature_names[i] for i in selected_indices]

    top_indices = np.argsort(importances)[-20:]

    print("top 20 most important features:")
    for idx in reversed(top_indices):
        if idx < len(selected_names):
            print("  " + selected_names[idx] + ": " + str(round(importances[idx], 4)))

    return rf_model, vectorizer, selector, selected_names


# -------------------------------------------------------
# STEP 6 - SAVE THE MODEL FILES
# save all the model parts so the api can load them later
# these pkl files are loaded by api_server.py
# -------------------------------------------------------

def save_model(model, vectorizer, selector, feature_names, accuracy, f1, roc_auc):
    print("\nsaving model files")
    print("-" * 40)

    joblib.dump(model,         'phishing_model.pkl')
    joblib.dump(vectorizer,    'tfidf_vectorizer.pkl')
    joblib.dump(selector,      'feature_selector.pkl')
    joblib.dump(feature_names, 'feature_names.pkl')

    # save some basic info about this training run
    metadata = {
        'model_name'   : 'Random Forest',
        'model_type'   : 'RandomForestClassifier',
        'accuracy'     : round(accuracy, 4),
        'f1_score'     : round(f1, 4),
        'roc_auc'      : round(roc_auc, 4),
        'dataset_size' : 82484,
        'training_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'features'     : 'TF-IDF (8000) + 29 handcrafted + SMOTE + SelectKBest (5000)',
        'n_estimators' : 200,
        'max_depth'    : 25
    }

    joblib.dump(metadata, 'model_metadata.pkl')

    print("phishing_model.pkl   saved")
    print("tfidf_vectorizer.pkl saved")
    print("feature_selector.pkl saved")
    print("feature_names.pkl    saved")
    print("model_metadata.pkl   saved")


# -------------------------------------------------------
# MAIN - runs everything in order
# -------------------------------------------------------

def main():
    print("random forest training script")
    print("=" * 50)

    # the dataset file must be in the same folder as this script
    data_path = 'phishing_email.csv'

    try:
        # load and prepare the data
        X_text, X_features, y = load_data(data_path)

        # do keyword analysis to understand the data
        analyze_keywords(X_text, y)

        # train the model and get back the results
        model, vectorizer, selector, feature_names = train_random_forest(X_text, X_features, y)

        # need to recalculate accuracy for saving into metadata
        # quick test on a sample to get the numbers
        X_text_train, X_text_test, X_feat_train, X_feat_test, y_train, y_test = train_test_split(
            X_text, X_features, y, test_size=0.2, random_state=42, stratify=y
        )
        X_test_tfidf    = vectorizer.transform(X_text_test)
        X_feat_test_arr = X_feat_test.values.astype(float)
        X_test_combined = hstack([X_test_tfidf, X_feat_test_arr])
        X_test_selected = selector.transform(X_test_combined)
        y_pred          = model.predict(X_test_selected)
        y_pred_proba    = model.predict_proba(X_test_selected)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        f1       = f1_score(y_test, y_pred)
        roc_auc  = roc_auc_score(y_test, y_pred_proba)

        # save everything
        save_model(model, vectorizer, selector, feature_names, accuracy, f1, roc_auc)

        print("\ntraining complete")
        print("accuracy : " + str(round(accuracy * 100, 2)) + "%")
        print("f1 score : " + str(round(f1, 4)))
        print("roc auc  : " + str(round(roc_auc, 4)))

        # quick sanity test on a sample phishing email
        test_email = "URGENT your account has been suspended click here to verify http://fake-bank.com/login"
        cleaned    = clean_text(test_email)
        print("\nquick test:")
        print("input  : " + test_email)
        print("cleaned: " + cleaned[:100])

        # next step is to run the comparison models
        print("\ndone. next step: run model_naive_bayes.py")

    except Exception as e:
        print("error: " + str(e))
        import traceback
        traceback.print_exc()
        print("\ntroubleshooting:")
        print("1. make sure phishing_email.csv is in the same folder")
        print("2. make sure imbalanced-learn is installed: pip install imbalanced-learn")
        print("3. if memory error, reduce max_features in the tfidf vectorizer")


if __name__ == "__main__":
    main()