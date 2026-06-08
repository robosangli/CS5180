import numpy as np

ARROWS = {
    0: '←',     # LEFT
    1: '↓',     # DOWN
    2: '→',     # RIGHT
    3: '↑',     # UP
}

# print 4x4 value table
def print_value_grid(V):
    print("\nValue Function:")
    print(np.round(V.reshape(4, 4), 3))

# print policy as arrows
def print_policy_grid(policy):
    print("\nPolicy:")

    for r in range(4):
        row = []
        for c in range(4):
            s = r * 4 + c
            a = policy[s]
            row.append(ARROWS[a])
        print(" ".join(row))