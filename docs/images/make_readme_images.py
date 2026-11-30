#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt
import pyspeckle

# fixed seed so that rerunning make readme reproduces the same images
np.random.seed(0)

target_length = 50000
target_std = 100

target_ave = 1200
y = pyspeckle.create_correlated(target_length, target_ave, target_std, 20, correlation="exponential")
ave = np.mean(y)
std = np.sqrt(np.var(y))
plt.text(target_length, ave, "  %d ± %d" % (round(ave), round(std)), fontsize=14)
plt.plot(y)
plt.plot([0, target_length], [target_ave, target_ave], ":k")

target_ave = 800
y = pyspeckle.create_correlated(target_length, target_ave, target_std, 50, correlation="exponential")
ave = np.mean(y)
std = np.sqrt(np.var(y))
plt.text(target_length, ave, "  %d ± %d" % (round(ave), round(std)), fontsize=14)
plt.plot(y)
plt.plot([0, target_length], [target_ave, target_ave], ":k")

target_ave = 400
y = pyspeckle.create_correlated(target_length, target_ave, target_std, 100, correlation="exponential")
ave = np.mean(y)
std = np.sqrt(np.var(y))
plt.text(target_length, ave, "  %d ± %d" % (round(ave), round(std)), fontsize=14)
plt.plot(y)
plt.plot([0, target_length], [target_ave, target_ave], ":k")

target_ave = 0
y = pyspeckle.create_correlated(target_length, target_ave, target_std, 500, correlation="exponential")
ave = np.mean(y)
std = np.sqrt(np.var(y))
plt.text(target_length, ave, "  %d ± %d" % (round(ave), round(std)), fontsize=14)
plt.plot(y)
plt.plot([0, target_length], [target_ave, target_ave], ":k")

plt.xlim(0, target_length * 1.25)
plt.title("Expected means are 1200, 800, 400, and 0 with std dev=%.0f" % target_std)
plt.xlabel("Sample number")
plt.ylabel("Exp Random Correlates")
plt.savefig("oneD_example.png", dpi=300)
plt.show()

y = pyspeckle.create_exponential((201, 201), 2)
pyspeckle.statistics_plot(y)
plt.savefig("twoD_speckle.png", dpi=300)
plt.show()
