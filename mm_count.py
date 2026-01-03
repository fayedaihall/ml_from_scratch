import torch
import matplotlib.pyplot as plt

N = torch.zeros((27,27), dtype=torch.int32)
words = open('names.txt', 'r').read().splitlines()

cs = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i, s in enumerate(cs)}
stoi['.'] = 0
itos = {i:s for s, i in stoi.items()}

for word in words:
    chs = ['.'] + list(word) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        x = stoi[ch1]
        y = stoi[ch2]
        N[x, y] += 1
        
plt.figure(figsize=(16,16))
plt.imshow(N, cmap='Blues')
for i in range(27):
    for j in range(27):
        c = itos[i] + itos[j]
        plt.text(j, i, c, ha='center', va='bottom', color='gray')
        plt.text(j, i, N[i,j].item(), ha='center', va='top', color='gray')

plt.axis('off')
plt.show()

    



