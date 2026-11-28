import os
import json
import time
from collections import Counter
import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from transformers import EsmTokenizer, EsmForSequenceClassification

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.makedirs('results', exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}", flush=True)

print("\n1. Loading Datasets", flush=True)

def load_fasta_split(fasta_path):
    records = list(SeqIO.parse(fasta_path, 'fasta'))
    seqs = [str(r.seq).upper() for r in records]
    labels = [int(r.id.split('label=')[1]) for r in records]
    ids = [r.id for r in records]
    return {'ids': ids, 'seqs': seqs, 'labels': labels}

train_data = load_fasta_split('data_splits/train.fasta')
splits = {
    'Original Test (Leakage)': load_fasta_split('data_splits/test.fasta'),
    'Non-Redundant 40% (Cross-set)': load_fasta_split('data_splits/test_nr40.fasta'),
    'Non-Redundant 40% (Clustered)': load_fasta_split('data_splits/test_nr40_cdhit.fasta'),
    'Non-Redundant 30% (Cross-set)': load_fasta_split('data_splits/test_nr30.fasta'),
    'Non-Redundant 30% (Clustered)': load_fasta_split('data_splits/test_nr30_cdhit.fasta'),
}

for name, s in splits.items():
    pos_cnt = sum(s['labels'])
    neg_cnt = len(s['labels']) - pos_cnt
    print(f"Split [{name}]: {len(s['labels'])} sequences (Positive: {pos_cnt}, Negative: {neg_cnt})", flush=True)

def compute_metrics(y_true, y_pred, y_prob=None):
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    macro_prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    macro_rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    pos_f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    neg_f1 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    pos_prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    pos_rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    neg_prec = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    neg_rec = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    
    roc_auc, pr_auc = None, None
    if y_prob is not None and len(set(y_true)) > 1:
        try:
            roc_auc = roc_auc_score(y_true, y_prob)
            pr_auc = average_precision_score(y_true, y_prob)
        except Exception:
            pass
            
    return {
        'accuracy': float(acc),
        'balanced_accuracy': float(bal_acc),
        'macro_f1': float(macro_f1),
        'macro_precision': float(macro_prec),
        'macro_recall': float(macro_rec),
        'pos_precision': float(pos_prec),
        'pos_recall': float(pos_rec),
        'pos_f1': float(pos_f1),
        'neg_precision': float(neg_prec),
        'neg_recall': float(neg_rec),
        'neg_f1': float(neg_f1),
        'roc_auc': float(roc_auc) if roc_auc is not None else None,
        'pr_auc': float(pr_auc) if pr_auc is not None else None,
        'confusion_matrix': cm
    }

results = {}

print("\n2. Evaluating Diamond BLASTp Baselines", flush=True)

cols = ['qseqid', 'sseqid', 'pident', 'length', 'mismatch', 'gapopen', 'qstart', 'qend', 'sstart', 'send', 'evalue', 'bitscore']
df_top5 = pd.read_csv('data_splits/diamond_test_vs_train_top5.tsv', sep='\t', names=cols)
df_top5['s_label'] = df_top5['sseqid'].apply(lambda x: int(x.split('label=')[1]))

hits_by_query = {}
for q, group in df_top5.groupby('qseqid'):
    hits_by_query[q] = group.to_dict('records')

def predict_diamond(split_ids, mode='top1', evalue_cutoff=1e-3):
    preds = []
    probs = []
    for qid in split_ids:
        hits = hits_by_query.get(qid, [])
        valid_hits = [h for h in hits if h['evalue'] <= evalue_cutoff]
        if not valid_hits:
            preds.append(0)
            probs.append(0.5)
        elif mode == 'top1':
            top_hit = valid_hits[0]
            pred = top_hit['s_label']
            conf = min(0.999, max(0.51, top_hit['pident'] / 100.0))
            prob = conf if pred == 1 else (1.0 - conf)
            preds.append(pred)
            probs.append(prob)
        elif mode == 'top5_weighted':
            weights = {0: 0.0, 1: 0.0}
            for h in valid_hits:
                weights[h['s_label']] += h['bitscore']
            tot = weights[0] + weights[1]
            if tot == 0:
                preds.append(0)
                probs.append(0.5)
            else:
                prob = weights[1] / tot
                preds.append(1 if prob >= 0.5 else 0)
                probs.append(prob)
    return np.array(preds), np.array(probs)

for split_name, s in splits.items():
    # Diamond Top-1
    d_preds, d_probs = predict_diamond(s['ids'], mode='top1')
    results.setdefault('Diamond BLASTp (Top-1)', {})[split_name] = compute_metrics(s['labels'], d_preds, d_probs)
    
    # Diamond Top-5 Weighted
    d5_preds, d5_probs = predict_diamond(s['ids'], mode='top5_weighted')
    results.setdefault('Diamond BLASTp (Top-5 Weighted)', {})[split_name] = compute_metrics(s['labels'], d5_preds, d5_probs)

print("\n3. Training & Evaluating AAC Baseline", flush=True)
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")
AA_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

def compute_aac(seqs):
    X = np.zeros((len(seqs), 20), dtype=np.float32)
    for row_idx, seq in enumerate(seqs):
        length = len(seq)
        if length == 0:
            continue
        counts = Counter(seq)
        for aa, i in AA_INDEX.items():
            X[row_idx, i] = counts.get(aa, 0) / length
    return X

X_train_aac = compute_aac(train_data['seqs'])
y_train = np.array(train_data['labels'])

aac_clf = LogisticRegression(max_iter=1000, random_state=42)
aac_clf.fit(X_train_aac, y_train)

for split_name, s in splits.items():
    X_test_aac = compute_aac(s['seqs'])
    aac_preds = aac_clf.predict(X_test_aac)
    aac_probs = aac_clf.predict_proba(X_test_aac)[:, 1]
    results.setdefault('AAC + Logistic Regression', {})[split_name] = compute_metrics(s['labels'], aac_preds, aac_probs)

print("\n4. Training & Evaluating DPC Baseline", flush=True)
DIPEPTIDES = [a1 + a2 for a1 in AMINO_ACIDS for a2 in AMINO_ACIDS]
DPC_INDEX = {dp: i for i, dp in enumerate(DIPEPTIDES)}

def compute_dpc(seqs):
    X = np.zeros((len(seqs), 400), dtype=np.float32)
    for row_idx, seq in enumerate(seqs):
        length = len(seq) - 1
        if length <= 0:
            continue
        for j in range(length):
            dp = seq[j:j+2]
            idx = DPC_INDEX.get(dp)
            if idx is not None:
                X[row_idx, idx] += 1
        X[row_idx] /= length
    return X

X_train_dpc = compute_dpc(train_data['seqs'])
dpc_clf = LogisticRegression(max_iter=1000, random_state=42)
dpc_clf.fit(X_train_dpc, y_train)

for split_name, s in splits.items():
    X_test_dpc = compute_dpc(s['seqs'])
    dpc_preds = dpc_clf.predict(X_test_dpc)
    dpc_probs = dpc_clf.predict_proba(X_test_dpc)[:, 1]
    results.setdefault('DPC (2-mer) + Logistic Reg', {})[split_name] = compute_metrics(s['labels'], dpc_preds, dpc_probs)

majority_class = Counter(y_train).most_common(1)[0][0]
for split_name, s in splits.items():
    dum_preds = np.full(len(s['labels']), majority_class)
    dum_probs = np.full(len(s['labels']), 0.5)
    results.setdefault('Majority Class Baseline', {})[split_name] = compute_metrics(s['labels'], dum_preds, dum_probs)

print("\n5. Evaluating ESM-2 Model Variants (8M, 35M, 150M)", flush=True)

model_configs = [
    ('AVP-ESM2-8m', 'models/AVP-ESM2-8m', 32),
    ('AVP-ESM2-35m', 'models/AVP-ESM2-35m', 24),
    ('AVP-ESM2-150m', 'models/AVP-ESM2-150m', 12),
]

def evaluate_esm_model(model_name, model_dir, batch_size):
    print(f"\nEvaluating {model_name} from {model_dir} (Batch size: {batch_size})...", flush=True)
    tok = EsmTokenizer.from_pretrained(model_dir)
    model = EsmForSequenceClassification.from_pretrained(model_dir)
    if device.type == 'cuda':
        model = model.half().to(device)
    else:
        model = model.to(device)
    model.eval()
    
    all_needed_seqs = {}
    for s_name, s in splits.items():
        for qid, seq in zip(s['ids'], s['seqs']):
            if qid not in all_needed_seqs:
                all_needed_seqs[qid] = seq
                
    print(f"Total unique sequences to evaluate for {model_name}: {len(all_needed_seqs)}", flush=True)
    
    sorted_items = sorted(all_needed_seqs.items(), key=lambda x: len(x[1]))
    sorted_qids = [x[0] for x in sorted_items]
    sorted_seqs = [x[1] for x in sorted_items]
    
    qid_to_prob = {}
    qid_to_pred = {}
    
    t0 = time.time()
    for i in range(0, len(sorted_seqs), batch_size):
        batch_qids = sorted_qids[i:i+batch_size]
        batch_seqs = sorted_seqs[i:i+batch_size]
        inputs = tok(
            batch_seqs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        ).to(device)
        
        with torch.inference_mode():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits.float(), dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            
        for qid, prob, pred in zip(batch_qids, probs, preds):
            qid_to_prob[qid] = float(prob)
            qid_to_pred[qid] = int(pred)
            
        if (i // batch_size) % 30 == 0 or (i + batch_size) >= len(sorted_seqs):
            elapsed = time.time() - t0
            processed = min(i + batch_size, len(sorted_seqs))
            print(f"[{model_name}] Progress: {processed}/{len(sorted_seqs)} ({processed/elapsed:.1f} seqs/s)", flush=True)
            
    for split_name, s in splits.items():
        s_preds = np.array([qid_to_pred[qid] for qid in s['ids']])
        s_probs = np.array([qid_to_prob[qid] for qid in s['ids']])
        results.setdefault(model_name, {})[split_name] = compute_metrics(s['labels'], s_preds, s_probs)
        
    del model
    del tok
    if device.type == 'cuda':
        torch.cuda.empty_cache()

for m_name, m_dir, b_size in model_configs:
    evaluate_esm_model(m_name, m_dir, b_size)

with open('results/evaluation_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\n\n=========================================================================================", flush=True)
print("BENCHMARK ACCURACY & MACRO F1 ACROSS SPLITS", flush=True)
print("=========================================================================================", flush=True)
split_display_order = list(splits.keys())
print(f"{'Method / Model':<30} | " + " | ".join([f"{sp[:14]:<14}" for sp in split_display_order]), flush=True)
print("-" * 115, flush=True)

for model_name, split_dict in results.items():
    row_str = f"{model_name:<30} | "
    metrics_strs = []
    for sp in split_display_order:
        m = split_dict[sp]
        metrics_strs.append(f"{m['accuracy']*100:5.2f}% (F1:{m['macro_f1']*100:4.1f})")
    row_str += " | ".join(metrics_strs)
    print(row_str, flush=True)

print("\n6. Generating Visualizations", flush=True)

models_to_plot = [
    'AVP-ESM2-150m',
    'AVP-ESM2-35m',
    'AVP-ESM2-8m',
    'Diamond BLASTp (Top-1)',
    'DPC (2-mer) + Logistic Reg',
    'AAC + Logistic Regression',
]

plot_splits = [
    'Original Test (Leakage)',
    'Non-Redundant 40% (Cross-set)',
    'Non-Redundant 30% (Cross-set)'
]

x = np.arange(len(plot_splits))
width = 0.12

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

for i, model_name in enumerate(models_to_plot):
    accs = [results[model_name][sp]['accuracy'] * 100 for sp in plot_splits]
    f1s = [results[model_name][sp]['macro_f1'] * 100 for sp in plot_splits]
    ax1.bar(x + i*width, accs, width, label=model_name, color=colors[i % len(colors)])
    ax2.bar(x + i*width, f1s, width, label=model_name, color=colors[i % len(colors)])

ax1.set_title('Accuracy Across Splits', fontsize=14, fontweight='bold')
ax1.set_xticks(x + width * (len(models_to_plot)-1)/2)
ax1.set_xticklabels(plot_splits, fontsize=10)
ax1.set_ylabel('Accuracy (%)', fontsize=12)
ax1.set_ylim(0, 105)
ax1.grid(axis='y', linestyle='--', alpha=0.5)

ax2.set_title('Macro F1-Score Across Splits', fontsize=14, fontweight='bold')
ax2.set_xticks(x + width * (len(models_to_plot)-1)/2)
ax2.set_xticklabels(plot_splits, fontsize=10)
ax2.set_ylabel('Macro F1 (%)', fontsize=12)
ax2.set_ylim(0, 105)
ax2.grid(axis='y', linestyle='--', alpha=0.5)
ax2.legend(loc='lower left', bbox_to_anchor=(1.02, 0.2), fontsize=10)

plt.tight_layout()
plt.savefig('results/redundancy_impact_comparison.png', dpi=300)
plt.close()
print("Saved results/redundancy_impact_comparison.png", flush=True)

print("\nEvaluation completed successfully!", flush=True)
