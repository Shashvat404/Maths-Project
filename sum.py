import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Simulate 200,000 random 4-card hands from a 52-card deck (values 2 to 14)
np.random.seed(42)
deck = np.array(list(range(2, 15)) * 4)  # 4 of each rank from 2 to 14 (Ace)
num_simulations = 270725
sum_values = []

for _ in range(num_simulations):
    hand = np.random.choice(deck, size=4, replace=False)
    sum_values.append(np.sum(hand))

sum_values = np.array(sum_values)

# Compute empirical mean and standard deviation
mu = np.mean(sum_values)
sigma = np.std(sum_values)

# Plot histogram of sum values
plt.figure(figsize=(10,6))
counts, bins, _ = plt.hist(sum_values, bins=range(8, 59), density=True,
                           alpha=0.6, color='skyblue', edgecolor='black',
                           label='Empirical Distribution')

# Overlay the normal distribution
x = np.linspace(min(sum_values), max(sum_values), 1000)
plt.plot(x, norm.pdf(x, mu, sigma), 'r--', label=f'Normal(μ={mu:.2f}, σ={sigma:.2f})')

# Formatting
plt.title("Sum of Card Values (4-Card Poker) with Normal Overlay")
plt.xlabel("Sum of Card Ranks")
plt.ylabel("Probability Density")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()