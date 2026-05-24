import csv
import math
import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer

FASTA_FILE = "/mnt/user-data/uploads/1779626137909_sample_sequences.fasta"
FASTQ_FILE = "/mnt/user-data/uploads/1779626137910_sample_reads.fastq"
EXPR_FILE  = "/mnt/user-data/uploads/1779626137908_expression_matrix.csv"

# ─────────────────────────────────────────────
# TASK 1.1  FASTA Parsing
# ─────────────────────────────────────────────
def parse_fasta(path):
    records = []
    current_id, current_seq = None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if current_id is not None:
                    records.append((current_id, "".join(current_seq)))
                current_id = line[1:].split()[0]
                current_seq = []
            else:
                current_seq.append(line.upper())
    if current_id is not None:
        records.append((current_id, "".join(current_seq)))
    return records

fasta_records = parse_fasta(FASTA_FILE)

fasta_summary = []
for seq_id, seq in fasta_records:
    length = len(seq)
    gc = (seq.count("G") + seq.count("C")) / length * 100 if length else 0
    first20 = seq[:20]
    fasta_summary.append({
        "ID": seq_id,
        "Length": length,
        "GC_Content_%": round(gc, 2),
        "First_20_bases": first20
    })

with open("/mnt/user-data/outputs/fasta_summary.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["ID","Length","GC_Content_%","First_20_bases"])
    writer.writeheader()
    writer.writerows(fasta_summary)

print("=== TASK 1.1: FASTA Summary ===")
print(f"{'ID':<20} {'Length':>8} {'GC%':>8} {'First 20 bases'}")
print("-"*60)
for r in fasta_summary:
    print(f"{r['ID']:<20} {r['Length']:>8} {r['GC_Content_%']:>7.2f}% {r['First_20_bases']}")

# ─────────────────────────────────────────────
# TASK 1.2  FASTQ Inspection
# ─────────────────────────────────────────────
def phred_score(ch):
    return ord(ch) - 33

def parse_fastq(path):
    reads = []
    with open(path) as f:
        lines = [l.rstrip('\n') for l in f]
    i = 0
    while i + 3 < len(lines):
        header = lines[i]
        seq    = lines[i+1]
        plus   = lines[i+2]
        qual   = lines[i+3]
        i += 4
        scores = [phred_score(c) for c in qual]
        reads.append({
            "id": header[1:].split()[0],
            "seq": seq,
            "qual": qual,
            "scores": scores,
            "length": len(seq),
            "avg_qual": np.mean(scores)
        })
    return reads

fastq_reads = parse_fastq(FASTQ_FILE)

all_scores = [s for r in fastq_reads for s in r["scores"]]
lengths    = [r["length"] for r in fastq_reads]
avg_quals  = [r["avg_qual"] for r in fastq_reads]

print("\n=== TASK 1.2: FASTQ Inspection ===")
print(f"  Total reads          : {len(fastq_reads)}")
print(f"  Min read length      : {min(lengths)}")
print(f"  Max read length      : {max(lengths)}")
print(f"  Avg quality (per-read mean): {np.mean(avg_quals):.2f}")
print(f"  Overall min Phred    : {min(all_scores)}")
print(f"  Overall max Phred    : {max(all_scores)}")

# ─────────────────────────────────────────────
# TASK 2.1  Read Filtering
# ─────────────────────────────────────────────
kept, removed = [], []
for r in fastq_reads:
    if r["avg_qual"] < 20 or r["length"] < 50:
        removed.append(r)
    else:
        kept.append(r)

print(f"\n=== TASK 2.1: Read Filtering ===")
print(f"  Reads kept   : {len(kept)}")
print(f"  Reads removed: {len(removed)}")

# ─────────────────────────────────────────────
# TASK 2.2  3′ End Trimming
# ─────────────────────────────────────────────
def trim_3prime(read, min_qual=20):
    scores = read["scores"]
    trim_pos = len(scores)
    for j in range(len(scores)-1, -1, -1):
        if scores[j] < min_qual:
            trim_pos = j
        else:
            break
    return read["seq"][:trim_pos], read["qual"][:trim_pos], scores[:trim_pos]

lengths_before = [r["length"] for r in kept]
trimmed_lengths = []
for r in kept:
    ts, tq, tsc = trim_3prime(r)
    trimmed_lengths.append(len(ts))

print(f"\n=== TASK 2.2: 3' End Trimming ===")
print(f"  Avg length before trimming: {np.mean(lengths_before):.2f} bp")
print(f"  Avg length after  trimming: {np.mean(trimmed_lengths):.2f} bp")

# ─────────────────────────────────────────────
# TASK 2.3  Missing Value Imputation
# ─────────────────────────────────────────────
df = pd.read_csv(EXPR_FILE, index_col=0)
missing_before = df.isnull().sum().sum()

imputer = KNNImputer(n_neighbors=5)
df_imputed = pd.DataFrame(imputer.fit_transform(df), index=df.index, columns=df.columns)
missing_after = df_imputed.isnull().sum().sum()

print(f"\n=== TASK 2.3: Missing Value Imputation ===")
print(f"  Missing values before imputation: {missing_before}")
print(f"  Missing values after  imputation: {missing_after}")

# ─────────────────────────────────────────────
# Store results for PDF
# ─────────────────────────────────────────────
results = {
    "fasta_summary": fasta_summary,
    "fastq_total": len(fastq_reads),
    "fastq_min_len": min(lengths),
    "fastq_max_len": max(lengths),
    "fastq_avg_qual": np.mean(avg_quals),
    "fastq_min_phred": min(all_scores),
    "fastq_max_phred": max(all_scores),
    "filter_kept": len(kept),
    "filter_removed": len(removed),
    "trim_before": np.mean(lengths_before),
    "trim_after": np.mean(trimmed_lengths),
    "missing_before": int(missing_before),
    "missing_after": int(missing_after),
}

import json
with open("/home/claude/results.json", "w") as f:
    json.dump(results, f)

print("\nDone. Results saved.")
