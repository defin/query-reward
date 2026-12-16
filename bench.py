import time, torch
from transformers import DistilBertConfig, DistilBertForSequenceClassification
m = DistilBertForSequenceClassification(DistilBertConfig(num_labels=1))
opt = torch.optim.AdamW(m.parameters(), lr=2e-5)
x = torch.randint(0, 30000, (16, 96))
t = time.time()
for _ in range(10):
    loss = m(input_ids=x).logits.mean()
    loss.backward(); opt.step(); opt.zero_grad()
print(f"{160 / (time.time() - t):.1f} sequences per second")
