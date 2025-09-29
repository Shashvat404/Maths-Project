import random
import matplotlib.pyplot as plt
import numpy as np

# ----- 1. Deck Setup -----
ranks = list(map(str, range(2, 11))) + ["J", "Q", "K", "A"]
suits = ["♠", "♡", "♢", "♣"]
deck = [(r, s) for r in ranks for s in suits]

# ----- 2. Helper Functions -----
def classify_hand(hand):
    """Classify a 4-card hand into categories (simplified for One Pair & Four of a Kind)."""
    ranks_only = [card[0] for card in hand]
    freq = [ranks_only.count(r) for r in set(ranks_only)]

    if 4 in freq:
        return "Four of a Kind"
    elif 2 in freq:
        return "One Pair"
    else:
        return "Other"

# ----- 3. Monte Carlo Simulation -----
N_total = 50000  # total simulations
checkpoints = np.logspace(2, np.log10(N_total), 100, dtype=int)  # log-spaced points

results = {"One Pair": [], "Four of a Kind": []}
counts = {"One Pair": 0, "Four of a Kind": 0}

for i in range(1, N_total + 1):
    hand = random.sample(deck, 4)
    cat = classify_hand(hand)
    if cat in counts:
        counts[cat] += 1

    if i in checkpoints:
        for key in results:
            results[key].append(counts[key] / i)

# ----- 4. Plotting -----
plt.figure(figsize=(8,5))
plt.plot(checkpoints, results["One Pair"], label="One Pair (Common)", color="blue")
plt.plot(checkpoints, results["Four of a Kind"], label="Four of a Kind (Rare)", color="red")

# Reference true probabilities (approx.)
plt.axhline(0.495, color="blue", linestyle="--", alpha=0.6)
plt.axhline(4.8e-05, color="red", linestyle="--", alpha=0.6)

plt.xscale("log")
plt.xlabel("Number of Simulated Hands (log scale)")
plt.ylabel("Estimated Probability")
plt.title("Monte Carlo Convergence of Hand Probabilities (4-card Poker)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()