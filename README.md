# PhishBuster 🛡️

ML-powered phishing email detection system integrated directly into Microsoft Outlook as a task pane add-in.

---

## What is PhishBuster?

PhishBuster is a Final Year Project that detects phishing emails in real-time using machine learning, built directly inside Microsoft Outlook. Instead of using a separate app or website, users can scan any email with one click from inside Outlook itself.

---

## How It Works

1. User opens an email in Microsoft Outlook
2. User clicks **Scan This Email** in the PhishBuster task pane
3. The add-in reads the email and sends it to the local Flask API
4. The Random Forest ML model analyses the email
5. The result is displayed — Safe, Suspicious, or Phishing Detected — with a confidence score and warning signs

---

## System Architecture
Outlook Add-in (HTML/CSS/JS)

↓

Flask API Server (localhost:5000)

↓

Random Forest ML Model (.pkl files)

---

## Model Performance

| Model | Accuracy | F1 Score | ROC AUC | False Negatives |
|---|---|---|---|---|
| Random Forest (Primary) | 95.71% | 0.9595 | 0.9928 | 189 |
| Naive Bayes | 88.70% | 0.8852 | 0.9296 | 1,393 |
| Logistic Regression | 98.36% | 0.9842 | 0.9986 | 125 |

Random Forest was selected as the primary model because it uses universal behavioural features that generalise to real-world emails and is the only model that generates human-readable warning signs for users.

---

## Features

- One-click email scanning inside Microsoft Outlook
- Real-time ML-based phishing detection
- Confidence score and warning signs display
- Trusted sender and domain whitelist
- Runtime model switcher (Random Forest / Naive Bayes / Logistic Regression)
- Fallback rule-based detection if model fails to load
- API connection status indicator

---

## Project Structure
PhishBuster/

├── ML_Model/

│   ├── model_random_forest.py       # Train Random Forest model

│   ├── model_naive_bayes.py         # Train Naive Bayes model

│   ├── model_logistic_regression.py # Train Logistic Regression model

│   ├── api_server.py                # Flask REST API server

│   └── (phishing_email.csv)         # Dataset - download separately

├── phishbuster/

│   ├── src/

│   │   └── taskpane/

│   │       ├── taskpane.html        # Add-in UI

│   │       └── taskpane.js          # Add-in logic

│   └── manifest.xml                 # Outlook add-in manifest

├── .gitignore

└── README.md
---

## Requirements

### Python (ML Model and API)
pip install flask flask-cors scikit-learn imbalanced-learn joblib numpy pandas scipy nltk

### Node.js (Outlook Add-in)
- Node.js v20.19.0 (use nvm to install correct version)
- npm install

---

## How to Run

### Step 1 — Download the dataset
Download `phishing_email.csv` from:
https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset

Place it inside the `ML_Model/` folder.

### Step 2 — Train the models
cd ML_Model

python model_random_forest.py

python model_naive_bayes.py

python model_logistic_regression.py

### Step 3 — Start the API server
python api_server.py
API will run on http://localhost:5000

### Step 4 — Start the Outlook add-in
cd phishbuster

npm install

npm start
Outlook will open automatically with the add-in loaded.

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| / | GET | API info and status |
| /health | GET | Check API and model status |
| /models | GET | List all models and metrics |
| /predict | POST | Analyse an email |
| /switch_model | POST | Switch active model |
| /stats | GET | Active model statistics |

---

## Security

- All email content is processed locally — no data sent to external servers
- OWASP ZAP security tested — 2 vulnerabilities identified and mitigated
- Content Security Policy header added
- CORS restricted to localhost only

---

## Dataset

The training dataset `phishing_email.csv` is not included in this repository due to GitHub file size limits (101 MB).

Download from Kaggle:
https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset

Dataset details:
- Total emails: 82,484
- Phishing: 42,889 (52%)
- Safe: 39,595 (48%)

---

## Author

**Ahmad**
Bachelor of Computer Science (Security System)
Universiti Kuala Lumpur (UniKL)

Supervisor: Prof. Dr. Shahrulniza Musa

---

## References

- Casido et al. (2025) — Tree-Based ML Models for Phishing Email Detection
- Kesarwani (2024) — Advanced Detection of Malicious URLs using ML
- Joseph (2025) — Anti-Phishing Adaptive AI Systems
- OWASP ML Security Top 10 (2023)
