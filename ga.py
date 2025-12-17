import numpy as np
import math
import random
import matplotlib.pyplot as plt
from copy import deepcopy
from tqdm import tqdm

def schaffer(x):
    # x[0] in [-100, 100], x[1] in [-100, 100]
    r = x[0] ** 2 + x[1] ** 2
    f = 4.5 - (np.power(np.sin(np.sqrt(r)), 2) - 0.5) / np.power((1 + 0.001*r), 2)
    return f

def fitness(x):
    return schaffer(x)

def init_pop(pop_size, bounds):
    pop_list = [np.array([random.uniform(bounds[0][0], bounds[0][1]), random.uniform(bounds[0][0], bounds[0][1])]) for _ in range(pop_size)]
    return pop_list

def wheel_selection(pop, fit_value):
    total_fitness = sum(fit_value)
    random_value = random.uniform(0, total_fitness)
    current = 0
    for p, f in zip(pop, fit_value):
        current += f
        if current > random_value:
            return p
        
def crossover(p1, p2, pc=0.9):
    if random.random() < pc:
        alpha = random.random()
        c1 = alpha*p1 + (1-alpha)*p2
        c2 = alpha*p2 + (1-alpha)*p1
        return c1, c2
    else:
        return p1.copy(), p2.copy()
    
def mutation(p, bounds, pm=0.1, step_size=3.0):
    for i in range(2):
        if random.random() < pm:
            p[i] += random.uniform(-step_size, step_size)
            p[i] = np.clip(p[i], bounds[i][0], bounds[i][1])
    return p

def genetic_algorithm(fit_func=None, pop_size=1000, generations=1000, bounds=[(-100,100),(-100,100)], pc=0.9, pm=0.1):

    pop = init_pop(pop_size, bounds)
    
    best_p = []
    best_fit_value = 0
    search_history = []

    for gen in tqdm(range(generations)):

        fit_value = [fit_func(p) for p in pop]

        good_idx = np.argmax(fit_value)
        good_p = pop[good_idx].copy()

        if fit_value[good_idx] > best_fit_value:
            best_fit_value = fit_value[good_idx]
            best_p = good_p

        search_history.append(good_p.copy())

        # new_pop = []
        new_pop = [good_p]



        while len(new_pop) < pop_size:
            p1 = wheel_selection(pop, fit_value)
            # p2 = wheel_selection(pop, fit_value)
            p2 = pop[random.randint(0, pop_size-1)]

            c1, c2 = crossover(p1, p2, pc)
            c1 = mutation(c1, bounds, pm)
            c2 = mutation(c2, bounds, pm)

            new_pop.append(c1)
            new_pop.append(c2)

        pop = new_pop[:pop_size]

    return best_p, best_fit_value, search_history

if __name__ == "__main__":

    np.random.seed(42)
    random.seed(42)

    best_x, best_f, search_history = genetic_algorithm(fit_func=fitness)

    print(f"best_x = {best_x}, best_f = {best_f}")

    x = [p[0] for p in search_history]
    y = [p[1] for p in search_history]

    plt.plot(x,y)
    plt.show()

