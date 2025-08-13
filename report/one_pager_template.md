# Tiny LLM Detector Benchmark — One-Pager (v0)

**Setup:**  
N = __ paragraphs (50% human, 50% AI).  
Slices: `paraphrase` = {none, light, heavy}, `language` = {en, es→en}, `domains` = {stem, policy, narrative}.  
Signals: perplexity, embeddings, stylometry.  
Metric: ROC-AUC.

---

## Headline results
- **Overall AUC (combo):** 0.877  
- **Drop under heavy paraphrase:** 0.877 → 0.784 (Δ = −0.093)  
- **ES→EN hurts perplexity by** 0.065 **more than embeddings** (Δ AUC)  

---

## Threshold performance

**Youden’s J (threshold = 0.5048):**
- Precision: 0.776  
- Recall: 0.750  
- F1: 0.763  
- FPR: 0.236  

**Best F1 (threshold = 0.4504):**
- Precision: 0.722  
- Recall: 0.867  
- F1: 0.788  
- FPR: 0.364  

---

## Takeaways
1. Model is solid overall but degrades under heavy paraphrasing.  
2. Translating EN→ES→EN impacts perplexity-based detection more than embeddings.  
3. Lowering the decision threshold boosts recall at the cost of more false positives — trade-off depends on use case.  

---

**Repro:**  
```bash
pip install -r requirements.txt
# Fill data/data.csv
python src/eval.py
# See:
#   results/metrics.csv
#   results/summary.txt

