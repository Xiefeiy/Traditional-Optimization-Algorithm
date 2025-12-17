import numpy as np
import math
import random
import matplotlib.pyplot as plt
from copy import deepcopy
from collections import deque
from tqdm import tqdm
import matplotlib.pyplot as plt

def schaffer(x):
    # x[0] in [-100, 100], x[1] in [-100, 100]
    r = x[0] ** 2 + x[1] ** 2
    f = 4.5 - (np.power(np.sin(np.sqrt(r)), 2) - 0.5) / np.power((1 + 0.001*r), 2)
    return f

def tabu_search(
        func,
        bounds=[(-100,100),(-100, 100)],
        max_iter=5000,
        tabu_tenure=30,
        neighborhood_size=30,
        step_size=3.0,
):
    x_c = np.array([random.uniform(bounds[0][0], bounds[0][1]), random.uniform(bounds[1][0], bounds[1][1])])
    f_c = func(x_c)

    global_best_x = x_c.copy()
    global_best_v = f_c
    search_history = []

    tabu_list = deque(maxlen=tabu_tenure)

    for i in tqdm(range(max_iter)):
        neighbors = []
        for _ in range(neighborhood_size):
            x_n = x_c + np.random.uniform(-step_size, step_size, size=2)
            x_n[0] = np.clip(x_n[0], bounds[0][0], bounds[0][1])
            x_n[1] = np.clip(x_n[1], bounds[1][0], bounds[1][1])
            neighbors.append(x_n)

        best_x = None
        best_v = 0.0

        for x_n in neighbors:
            v = func(x_n)
            tabu_flag = any(np.allclose(x_n, t, atol=1e-2) for t in tabu_list)
            if tabu_flag and v < global_best_v:
                continue
            if v > best_v:
                best_x = x_n.copy()
                best_v = v

        x_c = best_x
        f_c = best_v
        search_history.append(x_c.copy())

        tabu_list.append(x_c.copy())

        if f_c > global_best_v:
            global_best_x = x_c.copy()
            global_best_v = f_c

    return global_best_x, global_best_v,search_history


if __name__ == "__main__":

    np.random.seed(42)
    random.seed(42)
    best_x, best_v,search_history = tabu_search(schaffer)

    print(f"best_x = {best_x}, best_v = {best_v}")

    x = [p[0] for p in search_history]
    y = [p[1] for p in search_history]

    plt.plot(x,y)
    plt.show()

