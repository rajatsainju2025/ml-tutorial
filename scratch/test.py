"""A tiny decoder-only Transformer trained on a character-level toy corpus."""

import torch
from torch import nn


class TinyTransformer(nn.Module):
	def __init__(self, vocab_size, max_length=64, width=32, heads=4, layers=2):
		super().__init__()
		self.token_embedding = nn.Embedding(vocab_size, width)
		self.position_embedding = nn.Embedding(max_length, width)
		self.blocks = nn.ModuleList(
			[
				nn.TransformerEncoderLayer(
					d_model=width,
					nhead=heads,
					dim_feedforward=4 * width,
					batch_first=True,
					norm_first=True,
				)
				for _ in range(layers)
			]
		)
		self.norm = nn.LayerNorm(width)
		self.output = nn.Linear(width, vocab_size)

	def forward(self, tokens):
		_, length = tokens.shape
		positions = torch.arange(length, device=tokens.device)
		x = self.token_embedding(tokens) + self.position_embedding(positions)
		# True entries are masked, so each position can only attend to its past.
		causal_mask = torch.triu(
			torch.ones(length, length, device=tokens.device, dtype=torch.bool), diagonal=1
		)
		for block in self.blocks:
			x = block(x, src_mask=causal_mask)
		return self.output(self.norm(x))


def main():
	text = "the little transformer learns to predict the next character. "
	alphabet = sorted(set(text))
	to_id = {char: index for index, char in enumerate(alphabet)}
	data = torch.tensor([to_id[char] for char in text], dtype=torch.long)

	model = TinyTransformer(vocab_size=len(alphabet))
	optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
	sequence_length = 16

	for step in range(200):
		starts = torch.randint(0, len(data) - sequence_length - 1, (16,))
		inputs = torch.stack([data[i : i + sequence_length] for i in starts])
		targets = torch.stack([data[i + 1 : i + sequence_length + 1] for i in starts])

		logits = model(inputs)
		loss = nn.functional.cross_entropy(
			logits.reshape(-1, len(alphabet)), targets.reshape(-1)
		)
		optimizer.zero_grad()
		loss.backward()
		optimizer.step()

		if (step + 1) % 50 == 0:
			print(f"step {step + 1:3d} | loss {loss.item():.3f}")


if __name__ == "__main__":
	main()
