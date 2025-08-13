from transformers import GPT2LMHeadModel, GPT2TokenizerFast
import torch, math

_tok = GPT2TokenizerFast.from_pretrained("distilgpt2")
_model = GPT2LMHeadModel.from_pretrained("distilgpt2")
_model.eval()

def ppl(text: str) -> float:
    ids = _tok(text, return_tensors="pt", truncation=True, max_length=512).input_ids
    with torch.no_grad():
        loss = _model(ids, labels=ids).loss.item()
    return math.exp(loss)
