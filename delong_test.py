import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import norm
import matplotlib.pyplot as plt


def delong_test(y_true, scores1, scores2):
    """DeLong test to compare two correlated AUCs."""
    y_true = np.array(y_true)
    scores1 = np.array(scores1, dtype=float)
    scores2 = np.array(scores2, dtype=float)

    auc1 = roc_auc_score(y_true, scores1)
    auc2 = roc_auc_score(y_true, scores2)

    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)

    V10_1 = np.zeros(n_pos)
    V10_2 = np.zeros(n_pos)
    for i, pos_i in enumerate(pos_idx):
        V10_1[i] = (np.sum(scores1[pos_i] > scores1[neg_idx]) +
                    0.5 * np.sum(scores1[pos_i] == scores1[neg_idx])) / n_neg
        V10_2[i] = (np.sum(scores2[pos_i] > scores2[neg_idx]) +
                    0.5 * np.sum(scores2[pos_i] == scores2[neg_idx])) / n_neg

    V01_1 = np.zeros(n_neg)
    V01_2 = np.zeros(n_neg)
    for i, neg_i in enumerate(neg_idx):
        V01_1[i] = (np.sum(scores1[neg_i] < scores1[pos_idx]) +
                    0.5 * np.sum(scores1[neg_i] == scores1[pos_idx])) / n_pos
        V01_2[i] = (np.sum(scores2[neg_i] < scores2[pos_idx]) +
                    0.5 * np.sum(scores2[neg_i] == scores2[pos_idx])) / n_pos

    var1 = np.var(V10_1, ddof=1) / n_pos + np.var(V01_1, ddof=1) / n_neg
    var2 = np.var(V10_2, ddof=1) / n_pos + np.var(V01_2, ddof=1) / n_neg
    cov = np.cov(V10_1, V10_2)[0, 1] / n_pos + np.cov(V01_1, V01_2)[0, 1] / n_neg

    var_diff = var1 + var2 - 2 * cov
    se_diff = np.sqrt(var_diff)
    difference = auc1 - auc2
    z_stat = difference / se_diff
    p_value = 2 * (1 - norm.cdf(abs(z_stat)))

    return {
        'auc_human': auc1,
        'auc_llm': auc2,
        'difference': difference,
        'p_value': p_value,
        'ci_lower': difference - 1.96 * se_diff,
        'ci_upper': difference + 1.96 * se_diff
    }


def plot_roc(y_true, scores1, scores2, save_path='roc_comparison.png'):
    fpr1, tpr1, _ = roc_curve(y_true, scores1)
    fpr2, tpr2, _ = roc_curve(y_true, scores2)
    auc1 = roc_auc_score(y_true, scores1)
    auc2 = roc_auc_score(y_true, scores2)

    plt.figure(figsize=(10, 8))
    plt.plot(fpr1, tpr1, linewidth=2.5, label=f'Human (AUC={auc1:.3f})')
    plt.plot(fpr2, tpr2, linewidth=2.5, label=f'LLM (AUC={auc2:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve Comparison: Human vs LLM', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')


if __name__ == "__main__":
    df = pd.read_csv('data/final_icd_outcomes.csv')
    y_true = df['outcome'].values
    human_scores = df['iai_risk_gt'].values
    llm_scores = df['iai_risk_pred'].values

    results = delong_test(y_true, human_scores, llm_scores)

    print(f"Sample size: {len(y_true)}")
    print(f"IAI present: {np.sum(y_true==1)} ({100*np.mean(y_true):.1f}%)")
    print(f"Human AUC:  {results['auc_human']:.4f}")
    print(f"LLM AUC:    {results['auc_llm']:.4f}")
    print(f"Difference: {results['difference']:.4f}")
    print(f"P-value:    {results['p_value']:.4f}")
    print(f"95% CI:     [{results['ci_lower']:.4f}, {results['ci_upper']:.4f}]")

    plot_roc(y_true, human_scores, llm_scores)
