# implementing value iteration for frozen lake environment
import gymnasium as gym
import numpy as np

from utils import print_value_grid, print_policy_grid

# function returns V*, pi*, iterations.
def value_iteration(P, gamma=0.99, theta=1e-4):
    nS = len(P)         # number of states
    nA = len(P[0])      # number of actions
    V = np.zeros(nS)    # initialize value function

    threshold = theta * (1 - gamma) / gamma  # convergence threshold

    iterations = 0

    while True:
        iterations += 1
        V_new = np.zeros(nS)

        for s in range(nS):
            q_values = []
            for a in range(nA):
                q = 0
                for prob, next_state, reward, done in P[s][a]:
                    q += prob * (reward + gamma * V[next_state])
                q_values.append(q)
            V_new[s] = max(q_values)
        
        delta = np.max(np.abs(V_new - V))
        V = V_new

        if delta < threshold:
            break

    policy = np.zeros(nS, dtype=int)

    for s in range(nS):
        q_values = []
        for a in range(nA):
            q = 0
            for prob, next_state, reward, done in P[s][a]:
                q += prob * (reward + gamma * V[next_state])
            q_values.append(q)
        policy[s] = np.argmax(q_values)

    return V, policy, iterations

if __name__ == "__main__":
    env = gym.make('FrozenLake-v1', is_slippery=True)
    P = env.unwrapped.P

    V_star, pi_star, iters = value_iteration(P, gamma=0.99, theta=1e-4)

    print("Value Iteration")
    print("\n")
    print("Iterations:", iters)

    print_value_grid(V_star)
    print_policy_grid(pi_star)