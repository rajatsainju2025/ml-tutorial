import sys
import torch
from tokenizers import Tokenizer
from models import build

run, prompt = sys.argv[1], sys.argv[2]           # python generate.py dsv41-0 "The sun is"
tok = Tokenizer.from_file("tokenizer.json")
model = build(run.split("-")[0])
model.load_state_dict(torch.load(run + ".pt", map_location="cpu")["model"])
model.eval()

ids = torch.tensor([tok.encode(prompt).ids])
with torch.no_grad():
    for _ in range(100):
        logits = model(ids[:, -512:])[0, -1] / 0.8
        top, index = logits.topk(50)
        pick = index[torch.multinomial(top.softmax(-1), 1)]
        ids = torch.cat((ids, pick[None]), 1)
print(tok.decode(ids[0].tolist()))
