# implementing policy iteration for frozen lake environment
import gymnasium as gym
import numpy as np

from utils import print_value_grid, print_policy_grid

def evaluate_policy(P, policy, gamma):
    print("Evaluating policy...")
    nS = len(P)

    P_pi = np.zeros((nS, nS))
    R_pi = np.zeros(nS)

    for s in range(nS):
        a = policy[s]
        for prob, next_state, reward, done in P[s][a]:
            P_pi[s, next_state] += prob
            R_pi[s] += prob * reward

    A = np.eye(nS) - gamma * P_pi
    V = np.linalg.solve(A, R_pi)
    return V

def improve_policy(P, V, gamma):
    print("Improving policy...")
    nS = len(P)
    nA = len(P[0])
    policy = np.zeros(nS, dtype=int)

    for s in range(nS):
        q_values = []

        for a in range(nA):
            q = 0
            for prob, next_state, reward, done in P[s][a]:
                q += prob * (reward + gamma * V[next_state])
            q_values.append(q)
        policy[s] = np.argmax(q_values)
    return policy

def policy_iteration(P, gamma=0.99):
    print("Starting Policy Iteration...")
    nS = len(P)
    policy = np.zeros(nS, dtype=int)  # initialize policy to all zeros
    iterations = 0

    while True:
        iterations += 1
        V = evaluate_policy(P, policy, gamma)
        new_policy = improve_policy(P, V, gamma)

        if np.array_equal(policy, new_policy):
            break
        policy = new_policy

    return V, policy, iterations

if __name__ == "__main__":
    env = gym.make('FrozenLake-v1', is_slippery=True)
    P = env.unwrapped.P

    V_star, pi_star, iters = policy_iteration(P, gamma=0.99)
    
    print("Policy Iteration")
    print("\n")
    print("Iterations:", iters)

    print_value_grid(V_star)
    print_policy_grid(pi_star)