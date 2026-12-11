import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from sentence_transformers import SentenceTransformer

model = SentenceTransformer(r"C:\Users\zuzanna\.cache\huggingface\hub\models--sentence-transformers--all-MiniLM-L6-v2\snapshots\1110a243fdf4706b3f48f1d95db1a4f5529b4d41", local_files_only=True)
embeddings = model.encode(["Hello offline world!", "Semantic search runs locally."])
print(embeddings)
