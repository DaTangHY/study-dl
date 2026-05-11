import matplotlib.pyplot as plt
import numpy as np

y1, y2 = [], []

for i in range(20):
    y1.append(np.random.rand())
    y2.append(np.random.rand() * 2)

    plt.clf()
    plt.plot(y1, label='曲线1')
    plt.plot(y2, label='曲线2')
    plt.ylim(0, 2)
    plt.legend()
    plt.savefig('plot.png')