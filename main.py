import pandas as pd
import matplotlib.pyplot as plt

train = pd.read_csv("Train.csv")

# print(train.shape)
# print(train.head())

label = train.iloc[5, 0]

pixels = train.iloc[5, 1:].to_numpy()

print(label)
print(pixels.shape)

image = pixels.reshape(28, 28)

print(image.shape)

plt.imshow(image, cmap="gray")
plt.axis("off")
plt.show()