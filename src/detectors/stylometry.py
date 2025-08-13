import re
_STOP = set("the of and to a in that it is was i for on you he be with as by at have are".split())

def feats(text: str):
    toks = re.findall(r"\w+|\S", text)
    words = [t for t in toks if re.match(r"\w+", t)]
    sents = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    avg_sent_len = (sum(len(s.split()) for s in sents) / max(1, len(sents)))
    stop_rate = sum(w.lower() in _STOP for w in words)/max(1,len(words))
    punct_rate = sum(not re.match(r"\w+", t) for t in toks)/max(1,len(toks))
    ttr = len(set(w.lower() for w in words))/max(1,len(words))
    return [avg_sent_len, stop_rate, punct_rate, ttr]
