"""Monitoring simple : confiance moyenne et part de réponses incertaines."""
import sys

import pandas as pd

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "predictions.csv")
incertain = (df["verdict"] == "incertain").mean()
print(f"Prédictions        : {len(df)}")
print(f"Confiance moyenne  : {df['confiance'].mean():.0%}")
print(f"Part 'incertain'   : {incertain:.0%}")
print(df["classe"].value_counts().to_string())
if incertain > 0.3:
    print("ALERTE : beaucoup de photos incertaines, il faut ré-entraîner avec de nouvelles photos.")
