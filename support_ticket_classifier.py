import os
import re
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk

warnings.filterwarnings('ignore')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

# ── NLTK downloads ────────────────────────────────────────────
for pkg in ['stopwords', 'wordnet', 'punkt', 'punkt_tab']:
    nltk.download(pkg, quiet=True)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text: str) -> str:
    """
    Clean and preprocess ticket text:
    - Lowercase
    - Remove URLs and emails
    - Remove punctuation and numbers
    - Tokenize, remove stopwords, and lemmatize
    """
    text = str(text).lower()
    text = re.sub(r'http\S+|www\.\S+', '', text)   # Remove URLs
    text = re.sub(r'\S+@\S+', '', text)             # Remove emails
    text = re.sub(r'[^a-z\s]', '', text)            # Keep letters only
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return ' '.join(tokens)

def train_and_evaluate(X, y, label_encoder, task_name):
    """Train multiple models and return evaluation results."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
        'Naive Bayes':         MultinomialNB(),
    }

    print(f"\n{'='*55}")
    print(f"  {task_name}")
    print(f"{'='*55}")

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc    = accuracy_score(y_test, y_pred)
        results[name] = {'model': model, 'accuracy': acc, 'y_pred': y_pred}
        print(f"  {name:<25} Accuracy: {acc*100:.2f}%")

    best_name  = max(results, key=lambda k: results[k]['accuracy'])
    best       = results[best_name]
    print(f"\n  🏆 Best Model: {best_name} ({best['accuracy']*100:.2f}%)")

    print(f"\n  Class-wise Performance Analysis ({best_name}):")
    print(classification_report(
        y_test, best['y_pred'],
        target_names=label_encoder.classes_
    ))

    return best_name, best['model'], results, X_test, y_test

def save_confusion_matrix(y_true, y_pred, labels, title, filename, cmap):
    """Generate and save a high-quality confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap=cmap, colorbar=False)
    ax.set_title(title, fontsize=13, fontweight='bold')
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved Visual → {filename}")

def main():
    # Setup output directory
    os.makedirs('outputs', exist_ok=True)

    # 1. LOAD DATASET
    KAGGLE_FILE = 'data/all_tickets_processed_improved_v3.csv'
    
    if os.path.exists(KAGGLE_FILE):
        df_raw = pd.read_csv(KAGGLE_FILE)
        print(f"✅ Dataset loaded: {df_raw.shape[0]} rows")
        df = df_raw[['Document', 'Topic_group']].copy()
        df.columns = ['ticket_text', 'category']

        # Map categories to meaningful priority levels
        priority_map = {
            'Hardware':        'High',
            'Technical Issue': 'High',
            'Network':         'High',
            'Access':          'Medium',
            'Account':         'Medium',
            'Billing':         'Medium',
            'General Query':   'Low',
            'HR':              'Low',
        }
        df['priority'] = df['category'].map(priority_map).fillna('Medium')
    else:
        print("⚠️  Dataset not found at 'data/'. Please ensure the Kaggle dataset is present.")
        return

    df.dropna(subset=['ticket_text', 'category', 'priority'], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # 2. PREPROCESSING & TF-IDF
    print("\n⏳ Running NLP Pipeline (Cleaning, Tokenization, Lemmatization)...")
    df['clean_text'] = df['ticket_text'].apply(clean_text)
    
    print("⏳ Feature Extraction (TF-IDF Vectorization)...")
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
    X = tfidf.fit_transform(df['clean_text'])
    print(f"✅ Matrix created: {X.shape[0]} samples, {X.shape[1]} features")

    # 3. CATEGORY CLASSIFICATION
    le_cat = LabelEncoder()
    y_cat = le_cat.fit_transform(df['category'])
    best_cat_name, best_cat_model, cat_results, Xc_test, yc_test = train_and_evaluate(
        X, y_cat, le_cat, "TASK: CATEGORY CLASSIFICATION"
    )

    # 4. PRIORITY PREDICTION
    le_pri = LabelEncoder()
    y_pri = le_pri.fit_transform(df['priority'])
    best_pri_name, best_pri_model, pri_results, Xp_test, yp_test = train_and_evaluate(
        X, y_pri, le_pri, "TASK: PRIORITY PREDICTION"
    )

    # 5. VISUALIZATIONS
    print("\n📊 Generating and Saving Visual Insights...")
    
    save_confusion_matrix(
        yc_test, best_cat_model.predict(Xc_test), le_cat.classes_,
        f"Category Confusion Matrix ({best_cat_name})",
        "outputs/category_confusion_matrix.png", "Blues"
    )
    save_confusion_matrix(
        yp_test, best_pri_model.predict(Xp_test), le_pri.classes_,
        f"Priority Confusion Matrix ({best_pri_name})",
        "outputs/priority_confusion_matrix.png", "Oranges"
    )

    # Model comparison chart
    model_names = list(cat_results.keys())
    cat_accs = [cat_results[m]['accuracy'] for m in model_names]
    pri_accs = [pri_results[m]['accuracy'] for m in model_names]

    x = np.arange(len(model_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - width/2, cat_accs, width, label='Category Accuracy', color='#4F86C6')
    b2 = ax.bar(x + width/2, pri_accs, width, label='Priority Accuracy',  color='#F4A261')
    
    for bar in [*b1, *b2]:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{bar.get_height():.2f}', ha='center', fontsize=9)
    
    ax.set_xticks(x)
    ax.set_xticklabels(model_names)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Accuracy Score')
    ax.set_title('Cross-Model Performance Comparison', fontsize=13, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig('outputs/model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved Visual → outputs/model_comparison.png")

    # 6. LIVE DEMO / REAL-WORLD SIMULATION
    priority_emoji = {'High': '🔴', 'Medium': '🟡', 'Low': '🟢'}
    test_tickets = [
        "I was charged twice this month. Please refund the duplicate payment immediately!",
        "The app crashes every time I try to log in on my iPhone.",
        "I forgot my password and the reset link never arrives in my inbox.",
        "API returning 503 errors — my entire integration is down. Critical!",
    ]
    
    print(f"\n{'='*65}\n  💼 REAL-WORLD DECISION SIMULATION (LIVE PREDICTIONS)\n{'='*65}")
    for ticket in test_tickets:
        cleaned = clean_text(ticket)
        vec = tfidf.transform([cleaned])
        
        cat_idx = best_cat_model.predict(vec)[0]
        cat = le_cat.inverse_transform([cat_idx])[0]
        
        pri_idx = best_pri_model.predict(vec)[0]
        pri = le_pri.inverse_transform([pri_idx])[0]
        
        print(f"\n🎫 Ticket: \"{ticket[:60]}...\"")
        print(f"   📂 Classified Category : {cat}")
        print(f"   🚦 Automated Priority  : {priority_emoji.get(pri, '')} {pri}")

    print(f"\n{'='*65}\n  🏁 FINAL DEPLOYMENT SUMMARY\n{'='*65}")
    print(f"  Dataset size          : {len(df)} tickets")
    print(f"  Best Category Model   : {best_cat_name} ({cat_results[best_cat_name]['accuracy']*100:.2f}%)")
    print(f"  Best Priority Model   : {best_pri_name} ({pri_results[best_pri_name]['accuracy']*100:.2f}%)")
    print(f"  Visualizations saved  : outputs/")
    print('='*65)
    print("\n💡 Business Impact: This system automates routing and triage, reduces response\n   delay for critical issues, and scales support operations efficiently.")

if __name__ == "__main__":
    main()