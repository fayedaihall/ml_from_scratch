import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

words = open('names.txt').read().splitlines()

stoi = {s:i+1 for i, s in enumerate(sorted(list(set(''.join(words)))))}
stoi['.'] = 0
itos = {i:s for s, i in stoi.items()}

context_len = 3

def build_dataset(words):
    X, Y = [], []

    for word in words:
        context = [0] * context_len
        for ch in word + '.':
            idx = stoi[ch]
            X.append(context)
            Y.append(idx)
            context = context[1:] + [idx]

    X = torch.tensor(X)
    Y = torch.tensor(Y)
    print(X.shape, Y.shape)
    return X, Y

import random
random.seed(42)
random.shuffle(words)
n1 = int(0.8 * len(words))
n2 = int(0.9 * len(words))
Xtraining, Ytraing = build_dataset(words[:n1])
Xdev, Ydev = build_dataset(words[n1:n2])
Xtest, Ytest = build_dataset(words[n2:])

num_chars = len(stoi)
num_features = 30
num_layer1 = 1000
g = torch.Generator().manual_seed(2147483647)
C = torch.randn((num_chars, num_features), generator=g)
g = torch.Generator().manual_seed(2147483647)
W1 = torch.randn((context_len * num_features,  num_layer1), generator=g)
g = torch.Generator().manual_seed(2147483647)
b1 = torch.randn(num_layer1, generator=g)
g = torch.Generator().manual_seed(2147483647)
W2 = torch.randn((num_layer1, num_chars), generator=g)
g = torch.Generator().manual_seed(2147483647)
b2 = torch.randn(num_chars, generator=g)

parameters = [C, W1, b1, W2, b2]
for p in parameters:
    p.requires_grad = True


for i in range(50000):
    batch_idx = torch.randint(0, Xtraining.shape[0], (64,))
    emb = C[Xtraining[batch_idx]]
    h = torch.tanh(emb.view(-1, context_len * num_features) @ W1 + b1)
    logits = h @ W2 + b2
    # counts = logits.exp()
    # probs = counts / counts.sum(1, keepdim=True)
    # loss = -probs[torch.arange(len(Y[batch_idx])), Y[batch_idx]].log().mean()
    loss = F.cross_entropy(logits, Ytraing[batch_idx])

    for p in parameters:
        p.grad = None
    loss.backward()

    lr = 0.1 if i < 450000 else 0.01
    for p in parameters:
        p.data += -lr * p.grad

print("Training loss: ", loss)

emb = C[Xdev]
h = torch.tanh(emb.view(-1, context_len * num_features) @ W1 + b1)
logits = h @ W2 + b2
loss_dev = F.cross_entropy(logits, Ydev)
print("Dev loss: ", loss_dev)

emb = C[Xtest]
h = torch.tanh(emb.view(-1, context_len * num_features) @ W1 + b1)
logits = h @ W2 + b2
loss_test = F.cross_entropy(logits, Ytest)
print("Test loss: ", loss_test)

plt.figure(figsize=(8,8))
plt.scatter(C[:,0].data, C[:,1].data, s=200)
for i in range(C.shape[0]):
    plt.text(C[i,0].item(), C[i,1].item(), itos[i], ha='center', va='center', color='white')
plt.grid('minor')
plt.show()

g = torch.Generator().manual_seed(2147483647 + 10)
for _ in range(20):
    out = []
    context = [0] * context_len
    while True:
        emb = C[torch.tensor([context])]
        h = torch.tanh(emb.view(1, -1) @ W1 + b1)
        logits = h @ W2 + b2
        probs = torch.softmax(logits, dim=1)
        ix = torch.multinomial(probs, num_samples=1, generator=g).item()
        context = context[1:] + [ix]
        out.append(ix)
        if ix == 0:
            break
    print(''.join(itos[i] for i in out))


