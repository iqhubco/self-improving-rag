from datasets import load_dataset
import pandas as pd

ds = load_dataset("isaacus/legal-rag-bench", "qa", split="test")

print(ds[0])

df = pd.DataFrame(ds)

print(df.head())

df.to_csv("legal-rag-bench-qa.csv", index=False)