# api_server.py
# this is the flask api server for my phishing detector final year project
# it loads all three trained models and serves predictions through http endpoints
# the outlook add-in calls this server to get predictions
#
# security fixes applied after owasp zap scan:
# 1. content security policy header added
# 2. cors restricted to localhost only
# 3. additional security headers added (x-content-type, x-frame-options, x-xss-protection)
#
# how to run this:
# 1. make sure all three models are trained first by running:
#    python model_random_forest.py
#    python model_naive_bayes.py
#    python model_logistic_regression.py
# 2. then run this file: python api_server.py
# 3. the server will start on http://localhost:5000
# 4. keep this terminal open while using the outlook add-in

import sys
import re
import traceback
import time
import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix

try:
    from flask import Flask, request, jsonify
    from flask_cors import CORS
    import joblib
    print("all imports loaded successfully")
except ImportError as e:
    print("missing package: " + str(e))
    print("install with: pip install flask flask-cors joblib")
    sys.exit(1)

app = Flask(__name__)

# cors restricted to localhost only
# this fixes the owasp zap cross-domain misconfiguration finding
# previously cors was open to all origins which is a security risk
CORS(app, resources={
    r"/*": {
        "origins": [
            "https://localhost:3000",
            "http://localhost:3000"
        ]
    }
})


# -------------------------------------------------------
# SECURITY HEADERS
# added after owasp zap security scan found these issues:
# 1. content security policy (csp) header not set
# 2. cross-domain misconfiguration
# this function runs after every response and adds the headers
# -------------------------------------------------------

@app.after_request
def add_security_headers(response):

    # fix 1 - content security policy header not set
    # tells the browser only to load content from the same origin
    response.headers['Content-Security-Policy'] = "default-src 'self'"

    # fix 2 - prevents browser from guessing the content type
    response.headers['X-Content-Type-Options'] = 'nosniff'

    # fix 3 - prevents the api response from being embedded in an iframe
    response.headers['X-Frame-Options'] = 'DENY'

    # fix 4 - enables browser xss protection
    response.headers['X-XSS-Protection'] = '1; mode=block'

    return response


# -------------------------------------------------------
# MODEL REGISTRY
# store all three models in a dictionary
# each model has its own set of pkl files
# the active_model_key variable controls which one is used
#
# training scripts and their pkl files:
#   model_random_forest.py       -> phishing_model.pkl
#   model_naive_bayes.py         -> naive_bayes_model.pkl
#   model_logistic_regression.py -> logistic_regression_model.pkl
# -------------------------------------------------------

MODELS = {
    'random_forest': {
        'label'          : 'Random Forest + SMOTE',
        'model'          : None,
        'vectorizer'     : None,
        'selector'       : None,
        'scaler'         : None,
        'feature_names'  : None,
        'metadata'       : None,
        'needs_clip'     : False,
        'uses_scaler'    : False,
        'files': {
            'model'        : 'phishing_model.pkl',
            'vectorizer'   : 'tfidf_vectorizer.pkl',
            'selector'     : 'feature_selector.pkl',
            'feature_names': 'feature_names.pkl',
            'metadata'     : 'model_metadata.pkl'
        }
    },
    'naive_bayes': {
        'label'          : 'Naive Bayes',
        'model'          : None,
        'vectorizer'     : None,
        'selector'       : None,
        'scaler'         : None,
        'feature_names'  : None,
        'metadata'       : None,
        'needs_clip'     : True,
        'uses_scaler'    : False,
        'files': {
            'model'        : 'naive_bayes_model.pkl',
            'vectorizer'   : 'naive_bayes_vectorizer.pkl',
            'selector'     : 'naive_bayes_selector.pkl',
            'feature_names': 'naive_bayes_feature_names.pkl',
            'metadata'     : 'naive_bayes_metadata.pkl'
        }
    },
    'logistic_regression': {
        'label'          : 'Logistic Regression',
        'model'          : None,
        'vectorizer'     : None,
        'selector'       : None,
        'scaler'         : None,
        'feature_names'  : None,
        'metadata'       : None,
        'needs_clip'     : True,
        'uses_scaler'    : True,
        'files': {
            'model'        : 'logistic_regression_model.pkl',
            'vectorizer'   : 'logistic_regression_vectorizer.pkl',
            'selector'     : 'logistic_regression_selector.pkl',
            'scaler'       : 'logistic_regression_scaler.pkl',
            'feature_names': 'logistic_regression_feature_names.pkl',
            'metadata'     : 'logistic_regression_metadata.pkl'
        }
    }
}

# this controls which model is currently active
# default is random forest since it is the primary model
active_model_key = 'random_forest'


# small helper to get the currently active model config
def get_active_model():
    return MODELS[active_model_key]


# -------------------------------------------------------
# FEATURE COLUMNS
# these are the 29 handcrafted features in the correct order
# must match exactly what was used during training
# -------------------------------------------------------

FEATURE_COLUMNS = [
    'char_count', 'word_count', 'avg_word_length',
    'num_questions', 'num_exclamations', 'num_uppercase',
    'uppercase_ratio', 'num_urls', 'num_emails',
    'has_urgent', 'has_immediate', 'has_verify',
    'has_password', 'has_account', 'has_login',
    'has_click', 'has_suspended', 'has_security',
    'has_bank', 'has_update', 'has_confirm',
    'has_winner', 'has_prize', 'has_free',
    'has_limited', 'has_offer', 'has_guaranteed',
    'has_risk', 'has_alert'
]


# -------------------------------------------------------
# TEXT CLEANING
# same cleaning function used during training
# must be identical or predictions will be wrong
# -------------------------------------------------------

def clean_text(text):
    if not isinstance(text, str):
        text = str(text)

    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', ' URL ', text)
    text = re.sub(r'\S+@\S+', ' EMAIL ', text)
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s\.\?\!]', ' ', text)
    text = ' '.join(text.split())

    return text


# -------------------------------------------------------
# EXTRACT 29 HANDCRAFTED FEATURES
# same function used during training
# -------------------------------------------------------

def extract_features(text):
    f = {}

    f['char_count']       = len(text)
    f['word_count']       = len(text.split())
    f['avg_word_length']  = f['char_count'] / max(f['word_count'], 1)
    f['num_questions']    = text.count('?')
    f['num_exclamations'] = text.count('!')
    f['num_uppercase']    = sum(1 for c in text if c.isupper())
    f['uppercase_ratio']  = f['num_uppercase'] / max(len(text), 1)
    f['num_urls']         = text.count(' URL ')
    f['num_emails']       = text.count(' EMAIL ')

    for kw in ['urgent', 'immediate', 'verify', 'password', 'account',
               'login', 'click', 'suspended', 'security', 'bank',
               'update', 'confirm', 'winner', 'prize', 'free',
               'limited', 'offer', 'guaranteed', 'risk', 'alert']:
        f['has_' + kw] = int(kw in text)

    return f


# -------------------------------------------------------
# LOAD ALL MODELS AT STARTUP
# tries to load each model when the server starts
# if a model file is missing it will show a warning
# but the server will still run with whatever models loaded
# -------------------------------------------------------

def load_single_model(key):
    cfg   = MODELS[key]
    files = cfg['files']

    try:
        cfg['model']         = joblib.load(files['model'])
        cfg['vectorizer']    = joblib.load(files['vectorizer'])
        cfg['selector']      = joblib.load(files['selector'])
        cfg['feature_names'] = joblib.load(files['feature_names'])
        cfg['metadata']      = joblib.load(files['metadata'])

        # logistic regression also needs the scaler file
        if cfg['uses_scaler'] and 'scaler' in files:
            cfg['scaler'] = joblib.load(files['scaler'])

        print("  loaded: " + cfg['label'])
        return True

    except FileNotFoundError as e:
        print("  not found: " + cfg['label'] + " - " + str(e))
        print("  run the training script first to generate the pkl files")
        return False

    except Exception as e:
        print("  error loading " + cfg['label'] + ": " + str(e))
        return False


def load_all_models():
    print("loading all models...")
    results = {}
    for key in MODELS:
        results[key] = load_single_model(key)
    return results


# -------------------------------------------------------
# BUILD FEATURES FOR PREDICTION
# this runs the same pipeline steps used during training
# tfidf -> combine with handcrafted -> clip if needed
# -> selectkbest -> scale if needed -> ready for model
# -------------------------------------------------------

def build_features(cleaned_text, cfg):
    # get the handcrafted features for this email
    tf = extract_features(cleaned_text)

    # convert text to tfidf features using the saved vectorizer
    tfidf = cfg['vectorizer'].transform([cleaned_text])

    # combine tfidf with the 29 handcrafted features
    feat_array = np.array([[tf.get(col, 0) for col in FEATURE_COLUMNS]], dtype=float)
    combined   = hstack([tfidf, csr_matrix(feat_array)])

    # clip negative values for naive bayes and logistic regression
    # random forest does not need this step
    if cfg['needs_clip']:
        combined      = combined.tocsr()
        combined.data = np.clip(combined.data, 0, None)

    # apply feature selection using the saved selector
    selected = cfg['selector'].transform(combined)

    # apply scaling for logistic regression only
    # random forest and naive bayes do not use a scaler
    if cfg['uses_scaler'] and cfg['scaler'] is not None:
        selected = cfg['scaler'].transform(selected)

    return selected, tf


# -------------------------------------------------------
# PREDICTION FUNCTION
# runs the full pipeline and returns the result
# -------------------------------------------------------

def predict_email(email_text, sender='', subject=''):
    cfg = get_active_model()

    # if model not loaded fall back to rule based detection
    if cfg['model'] is None:
        return fallback_detection(email_text)

    try:
        cleaned      = clean_text(email_text)
        features, tf = build_features(cleaned, cfg)

        prediction    = cfg['model'].predict(features)[0]
        probabilities = cfg['model'].predict_proba(features)[0]
        confidence    = float(np.max(probabilities))
        phishing_prob = float(probabilities[1] if len(probabilities) > 1 else probabilities[0])

        # generate warning signs from the handcrafted features
        # these show the user why the email was flagged
        warning_signs = []

        if tf.get('has_urgent', 0):
            warning_signs.append('Uses urgent language')
        if tf.get('has_password', 0) or tf.get('has_login', 0):
            warning_signs.append('Requests account credentials')
        if tf.get('num_urls', 0) > 2:
            warning_signs.append('Contains ' + str(tf['num_urls']) + ' URLs')
        if tf.get('uppercase_ratio', 0) > 0.3:
            warning_signs.append('High percentage of uppercase text')
        if tf.get('num_exclamations', 0) > 3:
            warning_signs.append('Multiple exclamation marks')
        if tf.get('has_winner', 0) or tf.get('has_prize', 0):
            warning_signs.append('Contains prize or winner language')
        if tf.get('has_suspended', 0):
            warning_signs.append('Threatens account suspension')
        if tf.get('has_bank', 0):
            warning_signs.append('Mentions bank or financial account')

        return {
            'is_phishing'          : int(prediction),
            'confidence'           : confidence,
            'phishing_probability' : phishing_prob,
            'safe_probability'     : float(probabilities[0]),
            'status'               : 'Phishing' if prediction == 1 else 'Safe',
            'message'              : 'Potential phishing detected' if prediction == 1 else 'Email appears safe',
            'warning_signs'        : warning_signs[:5],
            'text_length'          : tf['char_count'],
            'num_urls'             : tf['num_urls'],
            'model_used'           : True,
            'active_model'         : active_model_key,
            'active_model_label'   : cfg['label']
        }

    except Exception as e:
        print("prediction error: " + str(e))
        traceback.print_exc()
        return fallback_detection(email_text)


# -------------------------------------------------------
# FALLBACK DETECTION
# simple rule based detection used when model is not loaded
# not as accurate as the ml models but better than nothing
# -------------------------------------------------------

def fallback_detection(email_text):
    text  = email_text.lower()
    score = 0
    warning_signs = []

    checks = [
        ('urgent',     20, 'Uses urgent language'),
        ('password',   15, 'Requests password'),
        ('login',      15, 'Requests login'),
        ('account',    15, 'Mentions account'),
        ('verify',     15, 'Requests verification'),
        ('click here', 10, 'Contains click here'),
        ('http://',    10, 'Uses insecure http link'),
        ('suspended',  10, 'Account suspension threat'),
        ('winner',     10, 'Claims you won something'),
        ('free',        5, 'Offers something free')
    ]

    for keyword, points, message in checks:
        if keyword in text:
            score += points
            warning_signs.append(message)

    urls = re.findall(r'http[s]?://', text)
    if urls:
        score += len(urls) * 5
        warning_signs.append('Contains ' + str(len(urls)) + ' links')

    if text.count('!') > 3:
        score += 10
        warning_signs.append('Multiple exclamation marks')

    is_phishing = score > 30
    confidence  = min(score / 100, 0.95)

    return {
        'is_phishing'          : 1 if is_phishing else 0,
        'confidence'           : confidence,
        'phishing_probability' : confidence if is_phishing else 1 - confidence,
        'safe_probability'     : 1 - confidence if is_phishing else confidence,
        'status'               : 'Phishing' if is_phishing else 'Safe',
        'message'              : 'Potential phishing detected (fallback mode)' if is_phishing else 'Email appears safe (fallback mode)',
        'warning_signs'        : warning_signs,
        'text_length'          : len(email_text),
        'num_urls'             : len(urls),
        'model_used'           : False,
        'active_model'         : 'fallback',
        'active_model_label'   : 'Fallback Rule Based'
    }


# -------------------------------------------------------
# API ENDPOINTS
# these are the urls the outlook add-in calls
# -------------------------------------------------------

# root endpoint - added so owasp zap can scan the api properly
# zap needs a 200 response at the base url to start scanning
@app.route('/', methods=['GET'])
def index():
    return jsonify({
        'service'  : 'Phishing Detection API',
        'version'  : '3.0',
        'status'   : 'running',
        'endpoints': ['/predict', '/switch_model', '/models', '/health', '/stats']
    })


# predict endpoint - the main endpoint used by the add-in
# receives email text and returns prediction result
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json

        if not data:
            return jsonify({'error': 'no data received'}), 400

        email_text = data.get('text', '')
        sender     = data.get('sender', '')
        subject    = data.get('subject', '')

        if not email_text:
            return jsonify({'error': 'no email text provided'}), 400

        result = predict_email(email_text, sender, subject)

        # add some extra info to the response
        result['request_time'] = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
        result['text_preview'] = email_text[:100] + '...' if len(email_text) > 100 else email_text

        return jsonify(result)

    except Exception as e:
        print("api error: " + str(e))
        return jsonify({
            'error'       : str(e),
            'is_phishing' : 0,
            'confidence'  : 0.5,
            'status'      : 'Error',
            'message'     : 'Something went wrong processing the request'
        }), 500


# switch model endpoint - lets the add-in change which model is active
# the dropdown in the outlook add-in calls this when user switches model
@app.route('/switch_model', methods=['POST'])
def switch_model():
    global active_model_key

    data      = request.json
    requested = data.get('model', '') if data else ''

    # check the requested model is valid
    if requested not in MODELS:
        return jsonify({
            'error'    : 'unknown model: ' + requested,
            'available': list(MODELS.keys())
        }), 400

    # check the requested model is actually loaded
    cfg = MODELS[requested]
    if cfg['model'] is None:
        return jsonify({
            'error'  : 'model not loaded, run the training script first: ' + requested,
            'loaded' : {k: MODELS[k]['model'] is not None for k in MODELS}
        }), 503

    # switch to the requested model
    active_model_key = requested
    print("switched to: " + cfg['label'])

    return jsonify({
        'success'            : True,
        'active_model'       : active_model_key,
        'active_model_label' : cfg['label'],
        'message'            : 'now using ' + cfg['label']
    })


# models endpoint - returns info about all three models
# the add-in uses this to sync the dropdown on load
@app.route('/models', methods=['GET'])
def list_models():
    result = {}

    for key, cfg in MODELS.items():
        meta = cfg.get('metadata') or {}
        result[key] = {
            'label'      : cfg['label'],
            'loaded'     : cfg['model'] is not None,
            'is_active'  : key == active_model_key,
            'accuracy'   : meta.get('accuracy', 'not available'),
            'f1_score'   : meta.get('f1_score', 'not available'),
            'roc_auc'    : meta.get('roc_auc', 'not available'),
            'cv_f1_mean' : meta.get('cv_f1_mean', 'not available'),
            'features'   : meta.get('features', 'not available'),
            'uses_scaler': cfg['uses_scaler'],
            'needs_clip' : cfg['needs_clip']
        }

    return jsonify({
        'active_model': active_model_key,
        'models'      : result
    })


# health endpoint - checks if the server and models are working
# the add-in calls this on load to show the green or red status dot
@app.route('/health', methods=['GET'])
def health():
    cfg    = get_active_model()
    status = 'healthy' if cfg['model'] is not None else 'degraded'

    return jsonify({
        'status'             : status,
        'active_model'       : active_model_key,
        'active_model_label' : cfg['label'],
        'model_loaded'       : cfg['model'] is not None,
        'all_models_loaded'  : {k: MODELS[k]['model'] is not None for k in MODELS},
        'service'            : 'Phishing Detection API',
        'version'            : '3.0',
        'endpoints'          : ['/predict', '/switch_model', '/models', '/health', '/stats']
    })


# stats endpoint - returns performance stats for the active model
@app.route('/stats', methods=['GET'])
def stats():
    cfg  = get_active_model()
    meta = cfg.get('metadata') or {}

    if cfg['model'] is None:
        return jsonify({'error': 'active model is not loaded'}), 503

    # get feature importances if the model supports it
    # random forest has this, naive bayes and logistic regression do not
    feature_importance = {}
    if hasattr(cfg['model'], 'feature_importances_'):
        try:
            importances = cfg['model'].feature_importances_
            fn = cfg.get('feature_names') or []
            if fn and len(fn) == len(importances):
                for idx in reversed(np.argsort(importances)[-10:]):
                    feature_importance[fn[idx]] = float(importances[idx])
        except Exception:
            pass

    return jsonify({
        'active_model'            : active_model_key,
        'active_model_label'      : cfg['label'],
        'model_type'              : str(type(cfg['model'])).split("'")[1],
        'accuracy'                : meta.get('accuracy', 'not available'),
        'f1_score'                : meta.get('f1_score', 'not available'),
        'roc_auc'                 : meta.get('roc_auc', 'not available'),
        'cv_f1_mean'              : meta.get('cv_f1_mean', 'not available'),
        'feature_importance_top10': feature_importance,
        'uses_scaler'             : cfg['uses_scaler'],
        'api_status'              : 'running'
    })


# -------------------------------------------------------
# START THE SERVER
# loads all models then starts flask on port 5000
# keep this terminal open while using the outlook add-in
# -------------------------------------------------------

if __name__ == '__main__':
    print("phishing detection api server")
    print("=" * 50)
    print("security fixes applied:")
    print("  - content security policy header added")
    print("  - cors restricted to localhost:3000 only")
    print("  - x-content-type-options header added")
    print("  - x-frame-options header added")
    print("  - x-xss-protection header added")
    print("=" * 50)
    print("training scripts:")
    print("  model_random_forest.py       -> random forest (primary model)")
    print("  model_naive_bayes.py         -> naive bayes (comparison)")
    print("  model_logistic_regression.py -> logistic regression (comparison)")
    print("=" * 50)

    # load all three models
    load_results = load_all_models()

    loaded_count = sum(load_results.values())
    print("\n" + str(loaded_count) + " out of " + str(len(MODELS)) + " models loaded")

    # warn if any model is missing
    if not load_results.get('random_forest'):
        print("warning: random forest not loaded, run model_random_forest.py first")

    if not load_results.get('naive_bayes'):
        print("warning: naive bayes not loaded, run model_naive_bayes.py first")

    if not load_results.get('logistic_regression'):
        print("warning: logistic regression not loaded, run model_logistic_regression.py first")

    print("\nactive model: " + MODELS[active_model_key]['label'])
    print("\nendpoints:")
    print("  GET  /              api info and available endpoints")
    print("  GET  /health        check api and model status")
    print("  GET  /models        list all models and their metrics")
    print("  POST /switch_model  switch active model without restarting")
    print("  POST /predict       analyse an email")
    print("  GET  /stats         get active model statistics")
    print("\nserver starting on http://localhost:5000")
    print("keep this terminal open while using the outlook add-in")
    print("press ctrl+c to stop the server")
    print("=" * 50)

    try:
        app.run(host='localhost', port=5000, debug=False, threaded=True)
    except Exception as e:
        print("failed to start server: " + str(e))
        print("check if port 5000 is already in use")
        print("to find the process: netstat -ano | findstr :5000")