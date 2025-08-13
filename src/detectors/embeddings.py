from sentence_transformers import SentenceTransformer, util

_model = SentenceTransformer("all-MiniLM-L6-v2")

def ai_score(text: str, ai_prototypes: list[str]) -> float:
    v = _model.encode([text], normalize_embeddings=True)
    A = _model.encode(ai_prototypes, normalize_embeddings=True)
    # max cosine similarity to AI prototypes (higher ~ more AI-like)
    return float(util.cos_sim(v, A).max())
