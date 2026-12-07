from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from data import load_raw, load_split, make_preprocessor
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt



data = load_raw()
X_te, y_te = load_split(data, 'test')
X_tr, y_tr = load_split(data, 'train')


leaf_values = list(range(1,1000))
depth = list(range(1,1000))

leaf_train_accs = []
leaf_test_accs = []     

for i in range(len(leaf_values)):
    leaf_tree = DecisionTreeClassifier(max_depth=depth[i],random_state=178, min_samples_leaf=leaf_values[i])
    fix = Pipeline([('pros',make_preprocessor(data)),('leaf',leaf_tree)])
    fix.fit(X_tr, y_tr)
    leaf_train_accs.append(accuracy_score(fix.predict(X_tr), y_tr))
    leaf_test_accs.append(accuracy_score(fix.predict(X_te), y_te))  

fig, ax = plt.subplots()
ax.plot(leaf_values,leaf_train_accs)
ax.plot(leaf_values,leaf_test_accs)
ax.set_xlabel("Leafs")
ax.set_ylabel("Score")
plt.show()

# RandomForestClassifier()