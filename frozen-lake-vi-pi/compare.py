# comparing both algorithms for gamma = [0.5, 0.9, 0.99, 0.999]

import time
import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

from vi import value_iteration
from pi import policy_iteration

def compare():
    env = gym.make('FrozenLake-v1', is_slippery=True)
    P = env.unwrapped.P
    
    gammas = [0.5, 0.9, 0.99, 0.999]

    vi_iters = []
    pi_iters = []

    for gamma in gammas:
        print("=" * 50)
        print(f"Comparing for gamma = {gamma}")

        start = time.perf_counter()
        _, _, vi_count = value_iteration(P, gamma=gamma, theta=1e-4)

        vi_time = time.perf_counter() - start

        start = time.perf_counter()
        _, _, pi_count = policy_iteration(P, gamma=gamma)

        pi_time = time.perf_counter() - start
        
        vi_iters.append(vi_count)
        pi_iters.append(pi_count)

        print(f"Value Iteration: {vi_count} iterations, Time: {vi_time:.4f} seconds")
        print(f"Policy Iteration: {pi_count} iterations, Time: {pi_time:.4f} seconds")

        plt.figure(figsize=(10, 5))

        plt.plot(gammas, vi_iters, marker='o', label='Value Iteration')
        plt.plot(gammas, pi_iters, marker='o', label='Policy Iteration')
        plt.xlabel('Gamma')
        plt.ylabel('Iterations to Converge')
        plt.title('Iterations to Converge vs Gamma')

        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    compare()