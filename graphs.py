import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


df = pd.read_csv("tf_training_metrics_normal.csv")
df2 = pd.read_csv("tf_training_metrics_base.csv")
#print(df)
#print(df2)

x = np.linspace(0, len(df['training_acc'])-1, len(df['training_acc']))
x2 = np.linspace(0, len(df2['training_acc'])-1, len(df2['training_acc']))+np.max(x)
print(x2)
fig1, ax = plt.subplots(2, 2, figsize=(7, 6))

# Training Loss
ax[0,0].plot(x, df['training_loss'], 
              color='royalblue', 
              linestyle='-', 
              linewidth=2, 
              label='finetune')
ax[0,0].set_title("Training Loss")
ax[0,0].set_ylabel("Cross Entropy Loss")
ax[0,0].set_xlabel("Epoch")
ax[0,0].set_xlim(0,x2[-1])
ax[0,0].plot(x2, df2['training_loss'], 
              color='royalblue', 
              linestyle='--', 
              linewidth=2, 
              label='base')
ax[0,0].axvline(np.max(x), color='gray', linestyle=':', linewidth=1)
ax[0,0].legend()

# Training Accuracy
ax[0,1].plot(x, df['training_acc'], 
              color='royalblue', 
              linestyle='-', 
              linewidth=2, 
              label='finetune')
ax[0,1].plot(x2, df2['training_acc'], 
              color='royalblue', 
              linestyle='--', 
              linewidth=2, 
              label='base')
ax[0,1].axvline(np.max(x), color='gray', linestyle=':', linewidth=1)
ax[0,1].set_title("Training Accuracy")
ax[0,1].set_ylabel("Accuracy")
ax[0,1].set_xlabel("Epoch")
ax[0,1].set_xlim(0,x2[-1])
ax[0,1].legend()

# Validation Loss
ax[1,0].plot(x, df['validation_loss'], 
              color='r', 
              linestyle='-', 
              linewidth=2, 
              label='finetune')
ax[1,0].plot(x2, df2['validation_loss'], 
              color='r', 
              linestyle='--', 
              linewidth=2, 
              label='base')
ax[1,0].axvline(np.max(x), color='gray', linestyle=':', linewidth=1)

ax[1,0].set_title("Validation Loss")
ax[1,0].set_ylabel("Cross Entropy Loss")
ax[1,0].set_xlabel("Epoch")
ax[1,0].set_xlim(0,x2[-1])
ax[1,0].legend()

# Validation Accuracy
ax[1,1].plot(x, df['validation_acc'], 
              color='r', 
              linestyle='-', 
              linewidth=2, 
              label='finetune')

ax[1,1].plot(x2, df2['validation_acc'], 
              color='r', 
              linestyle='--', 
              linewidth=2, 
              label='base')
ax[1,1].axvline(np.max(x), color='gray', linestyle=':', linewidth=1)

ax[1,1].set_title("Validation Accuracy")
ax[1,1].set_ylabel("Cross Entropy Loss")
ax[1,1].set_xlabel("Epoch")
ax[1,1].set_xlim(0,x2[-1])
ax[1,1].legend()

plt.tight_layout()
plt.savefig("normal_metrics.png")
plt.show()