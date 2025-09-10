# Untuk menghitung metrik dari hasil survey user

import pandas as pd

df = pd.read_csv("School Recommender System User Evaluation (Responses).csv")

# Initialize list for individual metrics
per_row_metrics = []

# Calculate per-row metrics
for idx, row in df.iterrows():
    recommended = [x.strip() for x in row['Hasil rekomendasi 3 teratas dari sistem (Tulis persis nama sekolah sesuai yang tampil)\n\nContoh: SMA Cinta Mulia 123, SMA Harapan 35, SMA Bintang 5'].split(',')]
    chosen = [x.strip() for x in row['Dari ketiga rekomendasi tersebut, sekolah mana saja yang benar-benar relevan untuk Anda? (Tulis persis nama sekolah sesuai yang tampil)\n\nContoh: SMA Cinta Mulia 123, SMA Harapan 35'].split(',')]

    hits = len(set(recommended) & set(chosen))
    precision = hits / len(recommended) if recommended else 0
    recall = hits / len(chosen) if chosen else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) else 0

    per_row_metrics.append({
        "row": idx + 1,
        "precision@3": precision,
        "recall@3": recall,
        "f1@3": f1
    })

per_row_df = pd.DataFrame(per_row_metrics)

# Print per-row metrics
print(per_row_df)

# Calculate and print averages
avg_precision = per_row_df["precision@3"].mean()
avg_recall = per_row_df["recall@3"].mean()
avg_f1 = per_row_df["f1@3"].mean()

print(f"\nAverage Precision@3: {avg_precision:.3f}")
print(f"Average Recall@3: {avg_recall:.3f}")
print(f"Average F1@3: {avg_f1:.3f}")