import os.path
from time import sleep
import matplotlib.pyplot as plt
import numpy as np


class DynamicPlot:
    """
    动态绘制折线，绘制后保存但不显示
    """
    def __init__(self, filename='plot.png', x_limit=20, y_limit=None):
        self.filename = filename
        self.x_limit = x_limit
        self.y_limit = y_limit
        self.data = {}
        self.labels = {}

        self._ensure_dir()

    def _ensure_dir(self):
        dir_path = os.path.dirname(self.filename)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)

    def add_curve(self, name, label=None, color=None):
        self.data[name] = []
        self.labels[name] = label or name

    def update(self, name, value):
        if name not in self.data:
            self.add_curve(name)
        self.data[name].append(value)

        # 如果数据超过x_limit，移除最早的数据
        if len(self.data[name]) > self.x_limit:
            self.data[name] = self.data[name][-self.x_limit:]

    def save_plot(self):
        plt.clf()

        for name, values in self.data.items():
            plt.plot(values, label=self.labels[name])

        if self.data:
            if self.y_limit:
                plt.ylim(self.y_limit)
            plt.legend()
            plt.grid(True, alpha=0.3)
        plt.savefig(self.filename)
        plt.close()

    def bulk_update(self, updates_dict):
        for name, value in updates_dict.items():
            self.update(name, value)
        self.save_plot()


if __name__ == '__main__':
    plotter = DynamicPlot('data/1/loss.png')
    plotter.add_curve('loss')
    plotter.add_curve('acc')

    for i in range(5):
        plotter.bulk_update({
            'loss': np.random.rand() * 0.5,
            'acc': np.random.rand() * 0.8 + 0.2
        })
        sleep(2)






