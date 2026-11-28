#!/usr/bin/env python3
import os
import sys
import shutil
import subprocess
import argparse
import pandas as pd
from Bio import SeqIO
from sklearn.model_selection import train_test_split


def check_tool(tool_name):
    if shutil.which(tool_name) is None:
        raise EnvironmentError(
            f"Required tool '{tool_name}' not found in PATH. "
            f"Please ensure '{tool_name}' is installed (e.g., via conda/mamba)."
        )


def create_initial_splits(pos_fasta, neg_fasta, output_dir, test_size=0.2, random_state=42):
    print(f"\n[Step 1] Loading sequences from '{pos_fasta}' and '{neg_fasta}'...")
    pos_records = list(SeqIO.parse(pos_fasta, 'fasta'))
    neg_records = list(SeqIO.parse(neg_fasta, 'fasta'))

    pos_seqs = [str(r.seq).upper() for r in pos_records]
    neg_seqs = [str(r.seq).upper() for r in neg_records]

    sequences = pos_seqs + neg_seqs
    labels = [1] * len(pos_seqs) + [0] * len(neg_seqs)

    print(f"  Total sequences: {len(sequences):,} (Virulent: {len(pos_seqs):,}, Non-Virulent: {len(neg_seqs):,})")

    train_seqs, test_seqs, train_labels, test_labels = train_test_split(
        sequences, labels, test_size=test_size, random_state=random_state, stratify=labels
    )

    os.makedirs(output_dir, exist_ok=True)
    train_fasta = os.path.join(output_dir, 'train.fasta')
    test_fasta = os.path.join(output_dir, 'test.fasta')

    print(f"  Writing training set ({len(train_seqs):,} seqs) -> {train_fasta}")
    with open(train_fasta, 'w') as f:
        for i, (seq, lab) in enumerate(zip(train_seqs, train_labels)):
            f.write(f">train_{i}|label={lab}\n{seq}\n")

    print(f"  Writing raw test set ({len(test_seqs):,} seqs) -> {test_fasta}")
    with open(test_fasta, 'w') as f:
        for i, (seq, lab) in enumerate(zip(test_seqs, test_labels)):
            f.write(f">test_{i}|label={lab}\n{seq}\n")

    return train_fasta, test_fasta


def run_diamond_leakage_search(train_fasta, test_fasta, output_dir, threads=8):
    check_tool('diamond')

    db_path = os.path.join(output_dir, 'train_diamond')
    tsv_path = os.path.join(output_dir, 'diamond_test_vs_train_sensitive.tsv')

    print(f"\n[Step 2] Building Diamond database from training set -> {db_path}.dmnd")
    makedb_cmd = [
        'diamond', 'makedb',
        '--in', train_fasta,
        '-d', db_path,
        '--threads', str(threads)
    ]
    subprocess.run(makedb_cmd, check=True)

    print(f"[Step 3] Running Diamond BLASTp (sensitive mode, E-value <= 10) -> {tsv_path}")
    blast_cmd = [
        'diamond', 'blastp',
        '-d', db_path,
        '-q', test_fasta,
        '-o', tsv_path,
        '--outfmt', '6', 'qseqid', 'sseqid', 'pident', 'length', 'mismatch',
        'gapopen', 'qstart', 'qend', 'sstart', 'send', 'evalue', 'bitscore',
        '--max-target-seqs', '1',
        '--sensitive',
        '-e', '10',
        '--threads', str(threads)
    ]
    subprocess.run(blast_cmd, check=True)

    return tsv_path


def filter_non_redundant_splits(train_fasta, test_fasta, diamond_tsv, output_dir, threads=8):
    check_tool('cd-hit')

    print(f"\n[Step 4] Calculating global sequence identity relative to shorter sequence...")
    train_lens = {r.id: len(r.seq) for r in SeqIO.parse(train_fasta, 'fasta')}
    test_records = {r.id: r for r in SeqIO.parse(test_fasta, 'fasta')}

    cols = ['qseqid', 'sseqid', 'pident', 'length', 'mismatch', 'gapopen',
            'qstart', 'qend', 'sstart', 'send', 'evalue', 'bitscore']
    df = pd.read_csv(diamond_tsv, sep='\t', names=cols)

    df['qlen'] = df['qseqid'].map(lambda x: len(test_records[x].seq))
    df['slen'] = df['sseqid'].map(train_lens)
    df['identical'] = df['pident'] * df['length'] / 100.0
    df['global_ident_shorter'] = df['identical'] / df[['qlen', 'slen']].min(axis=1)

    print(f"  Total test queries aligned by Diamond: {len(df):,}")

    thresholds = [
        ('nr40', 0.40, 'test_nr40.fasta', 'test_nr40_cdhit.fasta'),
        ('nr30', 0.30, 'test_nr30.fasta', 'test_nr30_cdhit.fasta')
    ]

    for label, thresh, nr_fname, cdhit_fname in thresholds:
        print(f"\n[Step 5] Processing {thresh*100:.0f}% sequence identity cutoff:")
        redundant_ids = set(df[df['global_ident_shorter'] >= thresh]['qseqid'])
        nr_records = [test_records[tid] for tid in test_records if tid not in redundant_ids]

        nr_path = os.path.join(output_dir, nr_fname)
        SeqIO.write(nr_records, nr_path, 'fasta')

        pos_count = sum(1 for r in nr_records if 'label=1' in r.id)
        neg_count = sum(1 for r in nr_records if 'label=0' in r.id)
        print(f"  Cross-set filtered split -> {nr_path}")
        print(f"    Total: {len(nr_records):,} (Virulent: {pos_count:,}, Non-Virulent: {neg_count:,})")
        print(f"    Sequences removed as redundant: {len(redundant_ids):,} ({len(redundant_ids)/len(test_records)*100:.1f}%)")

        cdhit_path = os.path.join(output_dir, cdhit_fname)
        print(f"  Clustering internally with CD-HIT (-c 0.4 -n 2) -> {cdhit_path}")
        cdhit_cmd = [
            'cd-hit',
            '-i', nr_path,
            '-o', cdhit_path,
            '-c', '0.4',
            '-n', '2',
            '-d', '0',
            '-T', str(threads)
        ]
        subprocess.run(cdhit_cmd, check=True, stdout=subprocess.DEVNULL)

        cdhit_records = list(SeqIO.parse(cdhit_path, 'fasta'))
        cdhit_pos = sum(1 for r in cdhit_records if 'label=1' in r.id)
        cdhit_neg = sum(1 for r in cdhit_records if 'label=0' in r.id)
        print(f"    Clustered representative sequences: {len(cdhit_records):,} (Virulent: {cdhit_pos:,}, Non-Virulent: {cdhit_neg:,})")


def main():
    parser = argparse.ArgumentParser(
        description="Generate training set and non-redundant benchmark splits (40% and 30% identity cutoffs)."
    )
    parser.add_argument('--pos', default='positive.fasta', help='Path to positive (virulent) FASTA file')
    parser.add_argument('--neg', default='negative.fasta', help='Path to negative (non-virulent) FASTA file')
    parser.add_argument('--output_dir', default='data_splits', help='Directory to save output splits')
    parser.add_argument('--threads', type=int, default=8, help='Number of CPU threads for Diamond and CD-HIT')
    parser.add_argument('--skip_initial_split', action='store_true',
                        help='Skip initial train/test split if data_splits/train.fasta already exists')

    args = parser.parse_args()

    train_fasta = os.path.join(args.output_dir, 'train.fasta')
    test_fasta = os.path.join(args.output_dir, 'test.fasta')

    if not args.skip_initial_split or not os.path.exists(train_fasta) or not os.path.exists(test_fasta):
        if not os.path.exists(args.pos) or not os.path.exists(args.neg):
            print(f"Error: Could not find input files '{args.pos}' and/or '{args.neg}'.", file=sys.stderr)
            sys.exit(1)
        train_fasta, test_fasta = create_initial_splits(args.pos, args.neg, args.output_dir)
    else:
        print(f"[Info] Using existing initial splits in '{args.output_dir}'")

    diamond_tsv = run_diamond_leakage_search(train_fasta, test_fasta, args.output_dir, threads=args.threads)
    filter_non_redundant_splits(train_fasta, test_fasta, diamond_tsv, args.output_dir, threads=args.threads)

    print("\n" + "="*70)
    print("SUCCESS: Non-redundant benchmark splits generated in", args.output_dir)
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
