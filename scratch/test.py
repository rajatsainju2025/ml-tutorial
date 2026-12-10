import torch
import torch.nn.functional as F

# 1. Knobs to tweak the experiment
MAX_NEW_TOKENS = 3
BLOCK_SIZE = 4
TEMPERATURE = 1.0
TOP_K = 2 # None will keep all 5 words vs 2 (zero out the bottom 3)
torch.manual_seed(42)

# 2. Tiny vocabulary & dummy model
vocab = ['The', 'cat', 'sat', 'on', 'mat']
stoi = {s: i for i, s in enumerate(vocab)}
itos = {i: s for s, i in stoi.items()}

def decode(tensor_1d):
    return [itos[i.item()] for i in tensor_1d]

def dummy_model(idx_cond):
    """
    Simulates self(idx_cond).
    Takes (B, T) token indices -> returns (B, 1, vocab_size) raw logits.
    """
    B, T = idx_cond.shape
    base_logits = torch.tensor([0.5, 1.0, 4.0, 3.0, 1.5])
    logits = base_logits.view(1, 1, -1).expand(B, 1, -1).clone()
    return logits, None


# 3. Step-by-step visualization of generate()
# Start with batch size B=1, sequence length T=2: ["The", "cat"]

idx = torch.tensor([[stoi["The"], stoi["cat"]]])
#idx = torch.tensor([[ stoi["The"], stoi["cat"], stoi["The"], stoi["cat"], stoi["The"], stoi["cat"] ]])
print("IDX Cond shape:", idx.shape)

print(f"INITIAL SEQUENCE (shape {tuple(idx.shape)}): {decode(idx[0])}\n" + "="*60)

MAX_NEW_TOKENS = 1

for step in range(MAX_NEW_TOKENS):
    
    # Line 1: Crop context is sequence exceed block size
    idx_cond = idx if idx.size(1) <= BLOCK_SIZE else idx[:, -BLOCK_SIZE:]
    # print("IDX Cond shape:", idx_cond.shape)

    # Line 2: Forward pass -> get raw logits for the next token
    logits, _ = dummy_model(idx_cond)
    print(f"2. Raw model logits: {logits[0, -1].tolist()} | shape={tuple(logits.shape)}")

    # 3: Pluck final step & scale by temperature
    logits = logits[:, -1, :] / TEMPERATURE
    print(f"3. Scaled by temp ({TEMPERATURE}): {[round(x, 2) for x in logits[0].tolist()]} | shape={tuple(logits.shape)}")

    # LINE 4: Top-K filtering (mask anything outside top K to -inf)
    if TOP_K is not None:
        v, _ = torch.topk(logits, min(TOP_K, logits.size(-1)))
        cutoff = v[:, [-1]] # The K-th largest value
        logits[logits < cutoff] = -float('Inf')
        print(f"4. After top_k={TOP_K} (cutoff={cutoff.item():.2f}): {[round(x, 2) if x != float('-inf') else '-inf' for x in logits[0].tolist()]}")


    # LINE 5: Softmax -> Convert logits into probabilities summing to 1.0
    probs = F.softmax(logits, dim=-1)
    prob_map = {vocab[i]: round(probs[0, i].item(), 3) for i in range(len(vocab))}
    print(f"5. Probabilities: {prob_map}")

    # LINE 6: Sample 1 token index form the probability distribution
    idx_next = torch.multinomial(probs, num_samples=1)
    print(f"6. Sampled idx_next: {idx_next.item()} ('{itos[idx_next.item()]}') | shape={tuple(idx_next.shape)}")

    # LINE 7: Append sampled token to running sequence
    idx = torch.cat((idx, idx_next), dim=1)
    print(f"7. Updated idx (shape {tuple(idx.shape)}): {decode(idx[0])}")