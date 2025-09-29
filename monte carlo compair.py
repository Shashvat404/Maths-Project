import random
from collections import Counter
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# reproducibility
random.seed(12345)
np.random.seed(12345)

# Deck: ranks 2..14 (Ace=14), suits S,H,D,C
ranks = list(range(2, 15))
suits = ['S','H','D','C']
deck = [(r,s) for r in ranks for s in suits]

# Exact counts (combinatorics)
exact_counts = {
    "Four of a Kind": 13,
    "Straight Flush": 44,
    "Flush (not SF)": 2816,
    "Straight (not SF)": 2772,
    "Three of a Kind": 2496,
    "Two Pair": 2808,
    "One Pair": 82368,
    "High Card": 177408
}
total_hands = math.comb(52,4)
exact_probs = {k: v/total_hands for k,v in exact_counts.items()}
categories = ["Four of a Kind","Straight Flush","Flush (not SF)","Straight (not SF)",
              "Three of a Kind","Two Pair","One Pair","High Card"]

def is_straight(ranks_list):
    uniq = sorted(set(ranks_list))
    if len(uniq) != 4:
        return False
    if max(uniq) - min(uniq) == 3:
        return True
    if set(uniq) == {14,2,3,4}:  # Ace-low
        return True
    return False

def classify_hand(hand):
    ranks_list = [r for r,s in hand]
    suits_list = [s for r,s in hand]
    rank_counts = sorted(Counter(ranks_list).values(), reverse=True)
    flush = (len(set(suits_list)) == 1)
    straight = is_straight(ranks_list)
    if rank_counts[0] == 4:
        return "Four of a Kind"
    if straight and flush:
        return "Straight Flush"
    if flush:
        return "Flush (not SF)"
    if straight:
        return "Straight (not SF)"
    if rank_counts[0] == 3:
        return "Three of a Kind"
    if rank_counts == [2,2]:
        return "Two Pair"
    if rank_counts[0] == 2:
        return "One Pair"
    return "High Card"

# Monte Carlo run
N_max = 100_000
checkpoints = [10_000, 50_000, 100_000]
counts = {cat: 0 for cat in categories}
counts_over_time = {}
sums = []
next_cp_idx = 0

for i in range(1, N_max + 1):
    hand = random.sample(deck, 4)
    cat = classify_hand(hand)
    counts[cat] += 1
    sums.append(sum([r for r,s in hand]))
    if next_cp_idx < len(checkpoints) and i == checkpoints[next_cp_idx]:
        counts_over_time[checkpoints[next_cp_idx]] = counts.copy()
        next_cp_idx += 1

# Build results DataFrame
results = []
for cat in categories:
    observed = counts[cat]
    p_hat = observed / N_max
    se = math.sqrt(p_hat * (1 - p_hat) / N_max)
    exact_p = exact_probs[cat]
    z = (p_hat - exact_p) / math.sqrt(exact_p * (1 - exact_p) / N_max)
    results.append({
        "Hand Type": cat,
        "Observed Count": observed,
        "MC Probability": p_hat,
        "MC SE": se,
        "Exact Probability": exact_p,
        "Abs Error": abs(p_hat - exact_p),
        "Z (vs exact)": z
    })
df_results = pd.DataFrame(results)
df_results.to_csv('mc_results_100000.csv', index=False)

# Plots: (1) MC vs exact bar, (2) convergence for One Pair & Four of a Kind, (3) histogram of sums + normal
# (Use matplotlib, one plot per figure; saved to files)

plt.figure(figsize=(10,6))
x = np.arange(len(categories))      
plt.bar(x - 0.2, df_results["MC Probability"], 0.4, label="MC Probability", yerr=df_results["MC SE"])
plt.bar(x + 0.2, df_results["Exact Probability"], 0.4, label="Exact Probability")
plt.xticks(x, df_results["Hand Type"], rotation=45)
plt.ylabel("Probability")
plt.title("Monte Carlo vs Exact Probability")
plt.legend()
plt.tight_layout()
plt.show()