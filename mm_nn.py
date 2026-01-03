
import torch
import torch.nn.functional as F

words = open('names.txt').read().splitlines()

stoi = {s:i+1 for i, s in enumerate(sorted(list(set(''.join(words)))))}
stoi['.'] = 0
itos = {i:s for s, i in stoi.items()}

# create the dataset
xs, ys = [], []
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        xs.append(ix1)
        ys.append(ix2)
xs = torch.tensor(xs)
ys = torch.tensor(ys)
num = xs.nelement()
print('number of examples: ', num)

# initalize the 'network'
g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27, 27), generator=g, requires_grad=True)

for i in range(1888):
    # forward
    xenc = F.one_hot(xs, num_classes=27).float()
    logits = xenc @ W
    counts = logits.exp()
    probs = counts / counts.sum(1, keepdim=True)
    loss = -probs[torch.arange(xs.nelement()), ys].log().mean() 
    # + 0.01 * (W**2).mean()
    print('loss: ', loss)

    # backpropagation
    W.grad = None
    loss.backward()

    # update weight
    W.data += -45.0 * W.grad


# finally, sample from the neural net model
g = torch.Generator().manual_seed(2147483647)
for i in range(15):
    out = []
    ix = 0
    while True:
        xenc = F.one_hot(torch.tensor([ix]), num_classes=len(stoi)).float()
        logits = xenc @ W
        counts = logits.exp()
        probs = counts / counts.sum(1, keepdim=True)
        ix = torch.multinomial(probs, num_samples=1, replacement=True, generator=g).item()
        out.append(itos[ix])
        if ix == 0:
            break
    print(''.join(out))