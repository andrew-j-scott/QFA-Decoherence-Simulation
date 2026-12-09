import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
# Alphabet
Sigma = {'a', 'b'}
# Basis States
plus = (1 / np.sqrt(2)) * np.array([[1], [1]], dtype=complex)
minus = (1 / np.sqrt(2)) * np.array([[1], [-1]], dtype=complex)
# Initial State
psi0 = plus.copy()
# Transition matrices
Ua = np.array([[1, 0], [0, -1]], dtype=complex)
Ub = np.array([[1, 0], [0, 1]], dtype=complex)
transitions = {'a': Ua, 'b': Ub}
# Accepting and rejecting states
P_accept = plus @ plus.conj().T
P_reject = minus @ minus.conj().T
# Decoherence matrix
def decoherence(rho, p):
    return np.array([[rho[0, 0], (1 - p) * rho[0, 1]],
                     [(1 - p) * rho[1, 0], rho[1, 1]]], dtype=complex)
# QFA simulation
def simulate_qfa(word, p):
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")
    if any(symbol not in Sigma for symbol in word):
        raise ValueError("Invalid input symbol.")
    rho = psi0 @ psi0.conj().T
    for symbol in word:
        U = transitions[symbol]
        rho = U @ rho @ U.conj().T
        rho = decoherence(rho, p)
    acceptance = np.real(np.trace(P_accept @ rho))
    rejection = np.real(np.trace(P_reject @ rho))
    return acceptance, rejection
# Test strings
test_words = ["", "a", "b",
              "aa", "ab", "ba", "bb",
              "aaa", "aab", "aba", "abb", "baa", "bab", "bba", "bbb",
              "aaaa", "aaab", "aaba", "abaa", "baaa", "aabbaababbabbababaaba",
              "abbaababababababbbaabaabaabaababbababbaabababababbaabaababbaba"]
# Labels for long strings
word_labels = [word if word not in [
    "aabbaababbabbababaaba",
    "abbaababababababbbaabaabaabaababbababbaabababababbaabaababbaba"]
    else ("Long String" if word == "aabbaababbabbababaaba"
    else "Really Long String")
    for word in test_words]
# Label empty string
word_labels = [label if label else "EMPTY" for label in word_labels]
# Decoherence values
p_values = [i / 10 for i in range(11)]
# Store results
results = {word:[] for word in test_words}
# Run experiments and create graphs
for p in p_values:
    acceptance_probs = []
    for word in test_words:
        acceptance, rejection = simulate_qfa(word, p)
        acceptance_probs.append(acceptance)
    # Create graph
    plt.figure(figsize=(10,5))
    plt.plot(range(len(test_words)), acceptance_probs, marker='o')
    plt.title("Acceptance Probability (p = " + str(round(p, 1)) + ")")
    plt.xlabel("Input String")
    plt.ylabel("Acceptance Probability")
    plt.xticks(range(len(test_words)), word_labels,
               rotation = 45, ha="right")
    plt.subplots_adjust(bottom=0.30)
    plt.ylim(0,1)
    plt.grid(True)
    #Save graph
    plt.savefig("acceptance_p_" + str(round(p, 1)) + ".png",
                bbox_inches="tight")
    print("Finished p =", round(p, 1))
# Create results table
fig, ax = plt.subplots(figsize=(16, 10))
ax.axis("off")
column_labels = ["Input"] + [str(round(p, 1)) for p in p_values]
table_data = []
for word in test_words:
    row = [word_labels[test_words.index(word)]]
    for p in p_values:
        acceptance, rejection = simulate_qfa(word, p)
        row. append(round(acceptance, 4))
    table_data.append(row)
table = ax.table(cellText=table_data, colLabels = column_labels, loc="center",
                 cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1, 1.5)
plt.title("QFA Acceptance Probability Results", pad=20)
plt.show()
#Create QFA state diagram
fig, ax = plt.subplots(figsize=(9,5))
ax.set_xlim(-2, 2)
ax.set_ylim(-1.5, 1.5)
ax.axis("off")
#States
ax.add_patch(Circle((-1, 0), 0.4, fill=False, linewidth=2))
ax.add_patch(Circle((-1, 0), 0.34, fill=False, linewidth=1))
ax.add_patch(Circle((1, 0), 0.4, fill=False, linewidth=2))
ax.text(-1, 0, "|+>", ha="center", va="center", fontsize=16)
ax.text(1, 0, "|->", ha = "center", va="center", fontsize=16)
ax.text(-1, -0.6, "Accepting", ha="center")
ax.text(1, -0.6, "Rejecting", ha="center")
#Starting arrow
ax.annotate("", xy=(-1.42, 0), xytext=(-1.9, 0),
            arrowprops=dict(arrowstyle="->", linewidth=1.5))
#Transitions for a
ax.annotate("", xy=(0.58, 0.15), xytext=(-0.58, 0.15),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.35"))
ax.annotate("", xy=(-0.58, -0.15), xytext=(0.58, -0.15),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.35"))
ax.text(0, 0.55, "a", ha="center", fontsize=13)
ax.text(0, -0.55, "a", ha="center", fontsize=13)
#Transitions for b
ax.annotate("", xy=(-0.85, 0.38), xytext=(-1.15, 0.38),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-2"))
ax.annotate("", xy=(1.15, 0.38), xytext=(0.85, 0.38),
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-2"))
ax.text(-1, 0.85, "b", ha="center", fontsize=13)
ax.text(1, 0.85, "b", ha="center", fontsize=13)
#Decoherence information
ax.text(0, -1.15, "The decoherence matrix is applied after each input symbol.",
        ha="center", fontsize=11)
ax.text(0, -1.4, "Final measurement determines acceptance or rejection.",
        ha="center", fontsize=11)
plt.title("Quantum Finite Automaton")
plt.savefig("QFA_state_diagram.png", bbox_inches="tight")
print("QFA state diagram saved.")
#Display graphs
plt.show()
