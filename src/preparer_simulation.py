import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/creditcard.csv")
X = df.drop("Class", axis=1)
y = df["Class"]
_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
test = X_test.copy()
test["Class"] = y_test
fraudes = test[test["Class"] == 1].sample(15, random_state=1)
normaux = test[test["Class"] == 0].sample(185, random_state=1)
sim = pd.concat([fraudes, normaux]).sample(frac=1, random_state=1)
sim.to_csv("data/simulation.csv", index=False)
print(sim.shape, "fraudes :", int(sim["Class"].sum()))