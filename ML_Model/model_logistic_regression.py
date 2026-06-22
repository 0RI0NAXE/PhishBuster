# model_logistic_regression.py
# this is the third model i am training for comparison
# i am using logistic regression with the same pipeline as random forest and naive bayes
# same dataset, same features, same smote, same selectkbest - only the classifier is different
# this makes the comparison between all three models fair
# make sure phishing_email.csv is in the same folder before running this
# after this is done, run api_server.py to start the flask server

import pandas as pd
import numpy as np
import re
import nltk
import joblib
import warnings

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MaxAbsScaler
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
# exact same function as the other two models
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
# exact same features as the other two models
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
# same as the other models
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
# STEP 4 - TRAIN LOGISTIC REGRESSION MODEL
# same pipeline as the other two models
# tfidf + handcrafted features + smote + selectkbest
# only the classifier is different
#
# important notes about logistic regression:
# i need to clip negative values before selectkbest because chi2 needs non-negative values
# i also use MaxAbsScaler after selectkbest to scale features to the same range
# this is important for logistic regression with saga solver to converge properly
# without scaling the different feature scales cause the model to not converge
# sublinear_tf=True is fine for logistic regression unlike naive bayes
# -------------------------------------------------------

def train_logistic_regression(X_text, X_features, y):
    print("\nstarting logistic regression training")
    print("=" * 50)

    # split data same way as other models for fair comparison
    print("step 1 - splitting data")
    X_text_train, X_text_test, X_feat_train, X_feat_test, y_train, y_test = train_test_split(
        X_text, X_features, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("train size: " + str(len(X_text_train)))
    print("test size: "  + str(len(X_text_test)))

    # tfidf vectorizer same settings as random forest
    # sublinear_tf=True is fine for logistic regression
    print("\nstep 2 - tfidf vectorisation")
    vectorizer = TfidfVectorizer(
        max_features=8000,
        stop_words=stopwords.words('english'),
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.95,
        sublinear_tf=True
    )

    X_train_tfidf = vectorizer.fit_transform(X_text_train)
    X_test_tfidf  = vectorizer.transform(X_text_test)

    # combine tfidf with the 29 handcrafted features
    print("\nstep 3 - combining tfidf and handcrafted features")
    X_train_combined = hstack([X_train_tfidf, csr_matrix(X_feat_train.values.astype(float))])
    X_test_combined  = hstack([X_test_tfidf,  csr_matrix(X_feat_test.values.astype(float))])

    print("combined train shape: " + str(X_train_combined.shape))

    # apply smote same as other models
    print("\nstep 4 - applying smote")
    print("before smote - class 0: " + str((y_train == 0).sum()) + " class 1: " + str((y_train == 1).sum()))

    smote = SMOTE(random_state=42, sampling_strategy='auto')
    X_resampled, y_resampled = smote.fit_resample(X_train_combined, y_train)

    print("after smote  - class 0: " + str((y_resampled == 0).sum()) + " class 1: " + str((y_resampled == 1).sum()))

    # clip negatives to 0 before chi2 feature selection
    # chi2 requires non-negative values
    # smote can produce tiny negatives during interpolation
    print("\nstep 5 - clipping negative values before feature selection")
    X_resampled      = X_resampled.tocsr()
    X_resampled.data = np.clip(X_resampled.data, 0, None)

    X_test_combined      = X_test_combined.tocsr()
    X_test_combined.data = np.clip(X_test_combined.data, 0, None)

    print("clipping done")

    # selectkbest same as other models
    print("\nstep 6 - selecting best 5000 features")
    selector = SelectKBest(chi2, k=5000)

    X_train_selected = selector.fit_transform(X_resampled, y_resampled)
    X_test_selected  = selector.transform(X_test_combined)

    print("selected train shape: " + str(X_train_selected.shape))
    print("selected test shape: "  + str(X_test_selected.shape))

    # scale features using maxabsscaler
    # this scales all features to the range -1 to 1
    # logistic regression with saga solver needs features on similar scale to converge
    # maxabsscaler works well with sparse matrices unlike standard scaler
    # without this step logistic regression may fail to converge and give bad results
    print("\nstep 7 - scaling features with maxabsscaler")
    scaler = MaxAbsScaler()

    X_train_scaled = scaler.fit_transform(X_train_selected)
    X_test_scaled  = scaler.transform(X_test_selected)

    print("scaling done")

    # train logistic regression
    # saga solver works best for large sparse datasets
    # max_iter 2000 to make sure it converges on this large dataset
    # tol 1e-3 slightly relaxed to speed up training
    # class_weight balanced adjusts weights based on class frequency
    print("\nstep 8 - training logistic regression")
    print("this may take a few minutes on the full dataset...")

    lr_model = LogisticRegression(
        C=1.0,
        solver='saga',
        max_iter=2000,
        random_state=42,
        n_jobs=-1,
        tol=1e-3
    )

    lr_model.fit(X_train_scaled, y_resampled)
    print("training done")

    # evaluate on test set
    print("\nstep 9 - evaluating model")
    y_pred       = lr_model.predict(X_test_scaled)
    y_pred_proba = lr_model.predict_proba(X_test_scaled)[:, 1]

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

    # show top predictive words based on logistic regression coefficients
    # positive coefficient means the word pushes toward phishing
    # negative coefficient means the word pushes toward safe
    print("\nstep 10 - checking top predictive features")
    feature_names    = list(vectorizer.get_feature_names_out()) + list(X_features.columns)
    selected_indices = selector.get_support(indices=True)
    selected_names   = [feature_names[i] for i in selected_indices]
    coefs            = lr_model.coef_[0]

    print("\ntop 10 words that indicate phishing:")
    for idx in np.argsort(coefs)[-10:][::-1]:
        print("  " + selected_names[idx] + ": " + str(round(coefs[idx], 4)))

    print("\ntop 10 words that indicate safe:")
    for idx in np.argsort(coefs)[:10]:
        print("  " + selected_names[idx] + ": " + str(round(coefs[idx], 4)))

    # cross validation using same pipeline
    print("\nstep 11 - running 3 fold cross validation")

    X_all_tfidf    = vectorizer.transform(X_text)
    X_all_combined = hstack([X_all_tfidf, csr_matrix(X_features.values.astype(float))])
    X_all_clipped  = X_all_combined.tocsr()
    X_all_clipped.data = np.clip(X_all_clipped.data, 0, None)

    cv_pipeline = ImbPipeline([
        ('smote',    SMOTE(random_state=42)),
        ('selector', SelectKBest(chi2, k=5000)),
        ('scaler',   MaxAbsScaler()),
        ('lr',       LogisticRegression(
                         C=1.0,
                         solver='saga',
                         max_iter=2000,
                         random_state=42,
                         n_jobs=-1,
                         tol=1e-3
                     ))
    ])

    cv        = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_scores = cross_val_score(cv_pipeline, X_all_clipped, y, cv=cv, scoring='f1', n_jobs=-1)

    print("cv f1 scores: " + str(cv_scores))
    print("mean cv f1 : " + str(round(cv_scores.mean(), 4)) + " +/- " + str(round(cv_scores.std() * 2, 4)))

    return lr_model, vectorizer, selector, scaler, selected_names, accuracy, f1, roc_auc, cv_scores


# -------------------------------------------------------
# STEP 5 - SAVE MODEL FILES
# save all pkl files so the api can load this model
# note: logistic regression has an extra scaler file
# compared to random forest and naive bayes
# -------------------------------------------------------

def save_model(model, vectorizer, selector, scaler, feature_names, accuracy, f1, roc_auc, cv_scores):
    print("\nsaving model files")
    print("-" * 40)

    joblib.dump(model,         'logistic_regression_model.pkl')
    joblib.dump(vectorizer,    'logistic_regression_vectorizer.pkl')
    joblib.dump(selector,      'logistic_regression_selector.pkl')
    joblib.dump(scaler,        'logistic_regression_scaler.pkl')
    joblib.dump(feature_names, 'logistic_regression_feature_names.pkl')

    metadata = {
        'model_name'    : 'Logistic Regression',
        'model_type'    : 'LogisticRegression',
        'accuracy'      : round(accuracy, 4),
        'f1_score'      : round(f1, 4),
        'roc_auc'       : round(roc_auc, 4),
        'cv_f1_mean'    : round(cv_scores.mean(), 4),
        'cv_f1_std'     : round(cv_scores.std(), 4),
        'dataset_size'  : 82484,
        'training_date' : pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'features'      : 'TF-IDF (8000) + 29 handcrafted + SMOTE + SelectKBest (5000) + MaxAbsScaler',
        'C'             : 1.0,
        'solver'        : 'saga',
        'note'          : 'MaxAbsScaler added after SelectKBest to fix convergence after SMOTE'
    }

    joblib.dump(metadata, 'logistic_regression_metadata.pkl')

    print("logistic_regression_model.pkl         saved")
    print("logistic_regression_vectorizer.pkl    saved")
    print("logistic_regression_selector.pkl      saved")
    print("logistic_regression_scaler.pkl        saved")
    print("logistic_regression_feature_names.pkl saved")
    print("logistic_regression_metadata.pkl      saved")


# -------------------------------------------------------
# MAIN
# -------------------------------------------------------

def main():
    print("logistic regression training script")
    print("=" * 50)

    data_path = 'phishing_email.csv'

    try:
        # load the data
        X_text, X_features, y = load_data(data_path)

        # train the model
        lr_model, vectorizer, selector, scaler, feature_names, accuracy, f1, roc_auc, cv_scores = train_logistic_regression(
            X_text, X_features, y
        )

        # save all model files
        save_model(lr_model, vectorizer, selector, scaler, feature_names, accuracy, f1, roc_auc, cv_scores)

        print("\ntraining complete")
        print("accuracy : " + str(round(accuracy * 100, 2)) + "%")
        print("f1 score : " + str(round(f1, 4)))
        print("roc auc  : " + str(round(roc_auc, 4)))

        # all three models are now done
        # next step is to start the api server
        print("\nall three models trained successfully")
        print("next step: run api_server.py to start the flask server")
        print("then open outlook and test the add-in")

    except Exception as e:
        print("error: " + str(e))
        import traceback
        traceback.print_exc()
        print("\ntroubleshooting:")
        print("1. make sure phishing_email.csv is in the same folder")
        print("2. make sure imbalanced-learn is installed: pip install imbalanced-learn")
        print("3. make sure scikit-learn is up to date: pip install --upgrade scikit-learn")
        print("4. if convergence warning appears increase max_iter value")


if __name__ == "__main__":
    main()