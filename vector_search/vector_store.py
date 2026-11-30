import chromadb
from sentence_transformers import SentenceTransformer

# 1) Embedding modelini yükle (ilk seferde internetten iner)
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# 2) Veri tabanını diske kaydedilecek şekilde aç
client = chromadb.PersistentClient(path="./chroma_db")
col = client.get_or_create_collection("docs")

# 3) Sahte chunk'lar (gerçeğini 1. bölümdeki arkadaş üretecek)
chunks = [
    {"text": "İşletim sistemi bellek yönetimini yapar.", "page": 3},
    {"text": "TCP güvenilir veri iletimi sağlar.", "page": 7},
    {"text": "Python yorumlanan bir programlama dilidir.", "page": 1},
]


def add_chunks(chunks):
    texts = [c["text"] for c in chunks]
    col.upsert(
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        documents=texts,
        embeddings=model.encode(texts).tolist(),
        metadatas=[{"page": c["page"]} for c in chunks],
    )


def search(query, k=2):
    emb = model.encode([query]).tolist()
    res = col.query(query_embeddings=emb, n_results=k)
    out = []
    for text, meta in zip(res["documents"][0], res["metadatas"][0]):
        out.append({"text": text, "page": meta["page"]})
    return out


if __name__ == "__main__":
    add_chunks(chunks)
    for r in search("RAM nasıl paylaştırılır?"):
        print(r)
