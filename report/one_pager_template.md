# Tiny LLM Detector Benchmark — One‑Pager (v0)

**Setup:** N=__ paragraphs (50% human, 50% AI). Slices: paraphrase={none,light,heavy}, language={en,es->en}, domains={stem,policy,narrative}. Signals: perplexity, embeddings, stylometry. Metric: ROC‑AUC.

**Headline results:**  
- Overall AUC (combo): __.__  
- Drop under heavy paraphrase: __.__ → __.__ (Δ __.__)  
- ES→EN hurts perplexity by __.__ more than embeddings (Δ AUC)

**Takeaways:**  
1) …  
2) …  
3) …

**Repro:** `pip install -r requirements.txt`; fill `data/data.csv`; run `python src/eval.py`; see `results/summary.txt`.
