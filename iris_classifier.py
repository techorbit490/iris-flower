"""
╔══════════════════════════════════════════════════════════════╗
║         IRIS FLOWER CLASSIFICATION — Full ML Pipeline        ║
║   Models: Logistic Regression | Decision Tree | Random Forest║
╚══════════════════════════════════════════════════════════════╝
"""

# ── Standard Library ──────────────────────────────────────────
import os
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

# ── Data & Math ───────────────────────────────────────────────
import numpy as np
import pandas as pd

# ── Visualization ─────────────────────────────────────────────
import matplotlib
matplotlib.use('Agg')           # Non-interactive backend (safe for scripts)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# ── Scikit-learn ──────────────────────────────────────────────
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, roc_auc_score
)

# ──────────────────────────────────────────────────────────────
# 0.  PATHS
# ──────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
DATA_DIR    = os.path.join(BASE_DIR, 'data')
STATIC_DIR  = os.path.join(BASE_DIR, 'static')
PLOTS_DIR   = os.path.join(STATIC_DIR, 'plots')

for d in [MODELS_DIR, DATA_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ──────────────────────────────────────────────────────────────
# 1.  LOAD & EXPLORE DATASET
# ──────────────────────────────────────────────────────────────
def load_and_explore():
    """Load Iris dataset, return a rich summary dict and DataFrame."""
    print("\n" + "═"*60)
    print("  STEP 1 — Loading & Exploring the Iris Dataset")
    print("═"*60)

    # Load from sklearn — the classic 150-sample flower dataset
    iris = load_iris()
    X    = iris.data          # shape (150, 4)
    y    = iris.target        # 0=setosa, 1=versicolor, 2=virginica

    # Build a tidy DataFrame for EDA
    df = pd.DataFrame(X, columns=iris.feature_names)
    df['species']      = y
    df['species_name'] = df['species'].map(
        {0: 'setosa', 1: 'versicolor', 2: 'virginica'}
    )

    # Save CSV so users can open it in Excel / Jupyter
    df.to_csv(os.path.join(DATA_DIR, 'iris.csv'), index=False)
    print(f"  ✓ Dataset saved → data/iris.csv")

    print(f"\n  Shape          : {df.shape}")
    print(f"  Features       : {list(iris.feature_names)}")
    print(f"  Target classes : {list(iris.target_names)}")
    print(f"  Missing values : {df.isnull().sum().sum()}")
    print(f"\n  Class distribution:\n{df['species_name'].value_counts().to_string()}")
    print(f"\n  Statistical summary:\n{df[iris.feature_names].describe().round(2).to_string()}")

    summary = {
        'n_samples'    : int(len(df)),
        'n_features'   : int(len(iris.feature_names)),
        'feature_names': list(iris.feature_names),
        'target_names' : list(iris.target_names),
        'class_counts' : df['species_name'].value_counts().to_dict(),
        'stats'        : df[iris.feature_names].describe().round(3).to_dict(),
    }
    return iris, X, y, df, summary


# ──────────────────────────────────────────────────────────────
# 2.  VISUALIZATION
# ──────────────────────────────────────────────────────────────
# Colour palette — one rich colour per species
SPECIES_PALETTE = {
    'setosa'    : '#7C3AED',   # violet
    'versicolor': '#059669',   # emerald
    'virginica' : '#DC2626',   # crimson
}

def make_plots(df, iris):
    """Generate all EDA plots; save as PNG files for the dashboard."""
    print("\n" + "═"*60)
    print("  STEP 2 — Generating Visualizations")
    print("═"*60)

    sns.set_theme(style='darkgrid', palette='muted')
    plt.rcParams.update({
        'figure.facecolor': '#0f1117',
        'axes.facecolor'  : '#1a1d27',
        'axes.labelcolor' : '#e2e8f0',
        'xtick.color'     : '#94a3b8',
        'ytick.color'     : '#94a3b8',
        'text.color'      : '#e2e8f0',
        'grid.color'      : '#2d3748',
        'grid.alpha'      : 0.5,
    })

    features   = iris.feature_names
    short_feat = ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width']

    # ── Plot 1: Pair Plot ──────────────────────────────────────
    pp = sns.pairplot(
        df.rename(columns=dict(zip(features, short_feat))),
        hue='species_name', palette=SPECIES_PALETTE,
        plot_kws={'alpha': .65, 's': 50},
        diag_kind='kde'
    )
    pp.figure.patch.set_facecolor('#0f1117')
    pp.figure.suptitle('Pair Plot — All Feature Combinations', y=1.01,
                        fontsize=14, color='#f8fafc', fontweight='bold')
    pp.savefig(os.path.join(PLOTS_DIR, 'pairplot.png'),
               dpi=120, bbox_inches='tight', facecolor='#0f1117')
    plt.close('all')
    print("  ✓ pairplot.png")

    # ── Plot 2: Correlation Heat-map ──────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5.5))
    corr = df[features].corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                linewidths=.5, ax=ax, cbar_kws={'shrink': .8},
                annot_kws={'size': 11})
    ax.set_xticklabels(short_feat, rotation=30, ha='right')
    ax.set_yticklabels(short_feat, rotation=0)
    ax.set_title('Feature Correlation Matrix', pad=14,
                 fontsize=14, fontweight='bold', color='#f8fafc')
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'correlation.png'),
                dpi=120, bbox_inches='tight', facecolor='#0f1117')
    plt.close('all')
    print("  ✓ correlation.png")

    # ── Plot 3: Box plots ─────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, feat, sf in zip(axes.flat, features, short_feat):
        sns.boxplot(data=df, x='species_name', y=feat,
                    palette=SPECIES_PALETTE, ax=ax,
                    width=.55, linewidth=1.2,
                    flierprops={'marker': 'o', 'markersize': 4, 'alpha': .5})
        ax.set_title(sf, fontsize=12, fontweight='bold', color='#f8fafc')
        ax.set_xlabel('')
        ax.set_ylabel('cm', color='#94a3b8')
        ax.tick_params(colors='#94a3b8')
    fig.suptitle('Feature Distribution by Species', fontsize=15,
                 fontweight='bold', color='#f8fafc', y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'boxplots.png'),
                dpi=120, bbox_inches='tight', facecolor='#0f1117')
    plt.close('all')
    print("  ✓ boxplots.png")

    # ── Plot 4: Violin plots ──────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, feat, sf in zip(axes, features[2:], short_feat[2:]):
        sns.violinplot(data=df, x='species_name', y=feat,
                       palette=SPECIES_PALETTE, ax=ax,
                       inner='box', linewidth=.8, alpha=.85)
        ax.set_title(sf, fontsize=12, fontweight='bold', color='#f8fafc')
        ax.set_xlabel('')
        ax.set_ylabel('cm', color='#94a3b8')
    fig.suptitle('Petal Features — Violin Plots', fontsize=14,
                 fontweight='bold', color='#f8fafc')
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'violin.png'),
                dpi=120, bbox_inches='tight', facecolor='#0f1117')
    plt.close('all')
    print("  ✓ violin.png")

    # ── Plot 5: Species count ─────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    counts  = df['species_name'].value_counts()
    bars    = ax.bar(counts.index,
                     counts.values,
                     color=[SPECIES_PALETTE[s] for s in counts.index],
                     width=.5, edgecolor='none')
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, val + .8,
                str(val), ha='center', va='bottom',
                fontsize=12, fontweight='bold', color='#f8fafc')
    ax.set_ylim(0, 65)
    ax.set_title('Class Distribution', fontsize=14,
                 fontweight='bold', color='#f8fafc', pad=12)
    ax.set_ylabel('Count', color='#94a3b8')
    ax.tick_params(colors='#94a3b8')
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'class_dist.png'),
                dpi=120, bbox_inches='tight', facecolor='#0f1117')
    plt.close('all')
    print("  ✓ class_dist.png")

    print("  All plots saved → static/plots/")


# ──────────────────────────────────────────────────────────────
# 3.  SPLIT + SCALE
# ──────────────────────────────────────────────────────────────
def prepare_data(X, y):
    """80/20 stratified split + StandardScaler fit on train only."""
    print("\n" + "═"*60)
    print("  STEP 3 — Splitting & Scaling Data")
    print("═"*60)

    # Stratified split keeps class proportions equal in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"  Train size : {X_train.shape[0]} samples")
    print(f"  Test  size : {X_test.shape[0]} samples")

    # Fit scaler on TRAIN only; transform both (prevents data leakage)
    scaler  = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # Persist the scaler so the web app can use it at inference time
    with open(os.path.join(MODELS_DIR, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    print("  ✓ Scaler saved → models/scaler.pkl")

    return X_train_s, X_test_s, y_train, y_test


# ──────────────────────────────────────────────────────────────
# 4.  TRAIN + EVALUATE ALL MODELS
# ──────────────────────────────────────────────────────────────
def train_and_evaluate(X_train, X_test, y_train, y_test, iris):
    """Train three classifiers; return list of result dicts."""
    print("\n" + "═"*60)
    print("  STEP 4 — Training & Evaluating Models")
    print("═"*60)

    # Define models with sensible hyper-parameters
    models_cfg = [
        (
            'Logistic Regression',
            LogisticRegression(max_iter=200, C=1.0, random_state=42),
        ),
        (
            'Decision Tree',
            DecisionTreeClassifier(max_depth=4, random_state=42),
        ),
        (
            'Random Forest',
            RandomForestClassifier(n_estimators=200, max_depth=6,
                                   random_state=42, n_jobs=-1),
        ),
    ]

    results = []

    for name, model in models_cfg:
        print(f"\n  ── {name} ──")

        # ① Fit the model
        model.fit(X_train, y_train)

        # ② Predict
        y_pred = model.predict(X_test)

        # ③ Metrics
        acc   = accuracy_score(y_test, y_pred)
        cv_sc = cross_val_score(model, X_train, y_train, cv=5)  # 5-fold CV on train

        # AUC needs probability estimates; Decision Tree supports it too
        y_prob = (model.predict_proba(X_test)
                  if hasattr(model, 'predict_proba') else None)
        auc = (roc_auc_score(y_test, y_prob, multi_class='ovr')
               if y_prob is not None else None)

        print(f"    Test Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
        print(f"    CV Mean±Std    : {cv_sc.mean():.4f} ± {cv_sc.std():.4f}")
        if auc:
            print(f"    ROC-AUC (OvR)  : {auc:.4f}")
        print(f"\n    Classification Report:\n")
        print(classification_report(y_test, y_pred,
                                    target_names=iris.target_names,
                                    digits=4))

        results.append({
            'name'      : name,
            'model'     : model,
            'accuracy'  : float(acc),
            'cv_mean'   : float(cv_sc.mean()),
            'cv_std'    : float(cv_sc.std()),
            'auc'       : float(auc) if auc else None,
            'y_pred'    : y_pred,
            'report'    : classification_report(
                y_test, y_pred,
                target_names=iris.target_names,
                output_dict=True),
        })

    return results


# ──────────────────────────────────────────────────────────────
# 5.  CONFUSION MATRICES PLOT
# ──────────────────────────────────────────────────────────────
def plot_confusion_matrices(results, y_test, iris):
    """One neat figure with 3 sub-plots."""
    print("\n" + "═"*60)
    print("  STEP 5 — Plotting Confusion Matrices")
    print("═"*60)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    cmap = sns.color_palette("rocket_r", as_cmap=True)

    for ax, res in zip(axes, results):
        cm = confusion_matrix(y_test, res['y_pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, ax=ax,
                    linewidths=1, linecolor='#0f1117',
                    xticklabels=iris.target_names,
                    yticklabels=iris.target_names,
                    cbar=False, annot_kws={'size': 13, 'weight': 'bold'})
        ax.set_title(f"{res['name']}\nAcc = {res['accuracy']:.2%}",
                     fontsize=12, fontweight='bold', color='#f8fafc', pad=10)
        ax.set_xlabel('Predicted', color='#94a3b8')
        ax.set_ylabel('Actual',    color='#94a3b8')
        ax.tick_params(colors='#94a3b8', labelsize=10)

    fig.suptitle('Confusion Matrices — All Models', fontsize=15,
                 fontweight='bold', color='#f8fafc', y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'confusion_matrices.png'),
                dpi=130, bbox_inches='tight', facecolor='#0f1117')
    plt.close('all')
    print("  ✓ confusion_matrices.png")


# ──────────────────────────────────────────────────────────────
# 6.  MODEL COMPARISON BAR CHART
# ──────────────────────────────────────────────────────────────
def plot_model_comparison(results):
    """Grouped bar chart: accuracy vs CV score for the 3 models."""
    print("\n" + "═"*60)
    print("  STEP 6 — Model Comparison Chart")
    print("═"*60)

    names      = [r['name'] for r in results]
    test_acc   = [r['accuracy'] for r in results]
    cv_means   = [r['cv_mean'] for r in results]

    x  = np.arange(len(names))
    w  = 0.35
    colours = ['#7C3AED', '#059669', '#DC2626']

    fig, ax = plt.subplots(figsize=(9, 5.5))
    b1 = ax.bar(x - w/2, test_acc, w, label='Test Accuracy',
                color=colours, alpha=.9, edgecolor='none')
    b2 = ax.bar(x + w/2, cv_means, w, label='CV Mean (5-fold)',
                color=colours, alpha=.45, edgecolor='none', hatch='//')

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + .003,
                f'{h:.3f}', ha='center', va='bottom',
                fontsize=9.5, color='#f8fafc', fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylim(.80, 1.03)
    ax.set_ylabel('Score', color='#94a3b8', fontsize=11)
    ax.set_title('Model Accuracy Comparison', fontsize=14,
                 fontweight='bold', color='#f8fafc', pad=12)
    ax.legend(framealpha=.2, labelcolor='#e2e8f0', fontsize=10)
    ax.tick_params(colors='#94a3b8')

    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'model_comparison.png'),
                dpi=130, bbox_inches='tight', facecolor='#0f1117')
    plt.close('all')
    print("  ✓ model_comparison.png")


# ──────────────────────────────────────────────────────────────
# 7.  FEATURE IMPORTANCE (Random Forest)
# ──────────────────────────────────────────────────────────────
def plot_feature_importance(results, iris):
    """Horizontal bar chart from Random Forest's feature_importances_."""
    rf_res = next(r for r in results if 'Random' in r['name'])
    rf     = rf_res['model']

    importances = rf.feature_importances_
    short_feat  = ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width']
    order       = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(7, 4))
    colours = ['#7C3AED', '#059669', '#DC2626', '#F59E0B']
    ax.barh([short_feat[i] for i in order],
            importances[order],
            color=[colours[i] for i in order],
            edgecolor='none', height=.55)
    for i, (feat, imp) in enumerate(zip([short_feat[o] for o in order],
                                        importances[order])):
        ax.text(imp + .003, i, f'{imp:.3f}', va='center',
                fontsize=10, color='#f8fafc', fontweight='bold')

    ax.set_xlim(0, .65)
    ax.set_xlabel('Importance Score', color='#94a3b8')
    ax.set_title('Random Forest — Feature Importance', fontsize=13,
                 fontweight='bold', color='#f8fafc', pad=10)
    ax.tick_params(colors='#94a3b8')

    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, 'feature_importance.png'),
                dpi=130, bbox_inches='tight', facecolor='#0f1117')
    plt.close('all')
    print("  ✓ feature_importance.png")


# ──────────────────────────────────────────────────────────────
# 8.  SAVE BEST MODEL
# ──────────────────────────────────────────────────────────────
def save_best_model(results):
    """Pickle the highest test-accuracy model."""
    print("\n" + "═"*60)
    print("  STEP 7 — Saving Best Model")
    print("═"*60)

    best = max(results, key=lambda r: r['accuracy'])
    path = os.path.join(MODELS_DIR, 'best_model.pkl')
    with open(path, 'wb') as f:
        pickle.dump(best['model'], f)

    print(f"  🏆 Best model : {best['name']}")
    print(f"     Accuracy   : {best['accuracy']:.4f}")
    print(f"     Saved to   : {path}")
    return best


# ──────────────────────────────────────────────────────────────
# 9.  PREDICT ON NEW SAMPLES
# ──────────────────────────────────────────────────────────────
def predict_new_samples(iris):
    """Load the saved model + scaler and predict on hand-crafted samples."""
    print("\n" + "═"*60)
    print("  STEP 8 — Predicting New Flower Measurements")
    print("═"*60)

    model_path  = os.path.join(MODELS_DIR, 'best_model.pkl')
    scaler_path = os.path.join(MODELS_DIR, 'scaler.pkl')

    with open(model_path,  'rb') as f: model  = pickle.load(f)
    with open(scaler_path, 'rb') as f: scaler = pickle.load(f)

    # Three representative samples: one per species (approx)
    # Columns: sepal_length, sepal_width, petal_length, petal_width
    new_flowers = np.array([
        [5.1, 3.5, 1.4, 0.2],   # Classic setosa
        [6.0, 2.9, 4.5, 1.5],   # Classic versicolor
        [6.7, 3.0, 5.5, 2.1],   # Classic virginica
    ])

    new_flowers_scaled = scaler.transform(new_flowers)
    preds        = model.predict(new_flowers_scaled)
    proba        = model.predict_proba(new_flowers_scaled)

    print(f"\n  {'Sample':<8} {'Inputs':<32} {'Prediction':<14} {'Confidence'}")
    print("  " + "─"*65)
    for i, (flower, pred, prob) in enumerate(zip(new_flowers, preds, proba), 1):
        name  = iris.target_names[pred]
        conf  = prob.max() * 100
        print(f"  #{i:<7} {str(flower):<32} {name:<14} {conf:.1f}%")

    return {'inputs': new_flowers.tolist(), 'predictions': preds.tolist(),
            'probabilities': proba.tolist(),
            'labels': iris.target_names.tolist()}


# ──────────────────────────────────────────────────────────────
# 10.  SAVE RESULTS JSON  (used by the dashboard)
# ──────────────────────────────────────────────────────────────
def save_results_json(summary, results, best, predictions):
    """Dump everything the frontend needs into a single JSON file."""
    payload = {
        'dataset'  : summary,
        'models'   : [
            {
                'name'    : r['name'],
                'accuracy': round(r['accuracy'], 4),
                'cv_mean' : round(r['cv_mean'], 4),
                'cv_std'  : round(r['cv_std'], 4),
                'auc'     : round(r['auc'], 4) if r['auc'] else None,
                'report'  : r['report'],
            }
            for r in results
        ],
        'best_model' : best['name'],
        'predictions': predictions,
    }
    path = os.path.join(STATIC_DIR, 'results.json')
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"\n  ✓ results.json saved → static/results.json")


# ──────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    iris, X, y, df, summary = load_and_explore()
    make_plots(df, iris)
    X_train, X_test, y_train, y_test = prepare_data(X, y)
    results  = train_and_evaluate(X_train, X_test, y_train, y_test, iris)
    plot_confusion_matrices(results, y_test, iris)
    plot_model_comparison(results)
    plot_feature_importance(results, iris)
    best        = save_best_model(results)
    predictions = predict_new_samples(iris)
    save_results_json(summary, results, best, predictions)

    print("\n" + "═"*60)
    print("  ✅  Pipeline complete!  Run dashboard.html to view results.")
    print("═"*60 + "\n")
