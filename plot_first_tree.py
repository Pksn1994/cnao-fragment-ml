from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

saved = joblib.load("results/random_forest_v1/model.joblib")
forest = saved["model"]
first_tree = forest.estimators_[0]

Path("plots").mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(18, 9))

plot_tree(
    first_tree,
    feature_names=saved["features"],
    class_names=[f"Z={z}" for z in forest.classes_],
    max_depth=2,
    filled=True,
    rounded=True,
    impurity=False,
    label="none",
    fontsize=10,
    ax=ax,
)

ax.set_title("First tree in the Random Forest: upper levels")
fig.tight_layout()
fig.savefig("plots/first_tree.png", dpi=200)
plt.close(fig)

print("Saved: plots/first_tree.png")