from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from data import load_raw, load_split, make_preprocessor
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt




#
# leaf_values = [1,5,10,20,50,100,200,300,500,1000]
# depth = list(range(1,1000))



def decision_tune_leaf(X_te, y_te, X_tr, y_tr):
    #less than 300 for the leaf values
    # leaf_values = [1,5,10,20,50,100,200,400,500,1000]
    # leaf_values = [1,5,10,20,50,100,200,300]
    #more than 100 less than 250
    # leaf_values = [130,140,150,160,170,180]
    #around 140 to 170
    # leaf_values = [140,145,150,155,160,165,170]
    #this is the perfect range
    leaf_values = list(range(145,161))
    leaf_train_accs = []
    leaf_test_accs = []     
    for i in range(len(leaf_values)):
        leaf_tree = DecisionTreeClassifier(random_state=178, min_samples_leaf=leaf_values[i])
        fix = Pipeline([('pros',make_preprocessor(data)),('leaf',leaf_tree)])
        fix.fit(X_tr, y_tr)
        leaf_train_accs.append(accuracy_score(fix.predict(X_tr), y_tr))
        leaf_test_accs.append(accuracy_score(fix.predict(X_te), y_te))  

    # print(leaf_train_accs)
    # print(leaf_test_accs)
    fig, ax = plt.subplots()
    ax.plot(leaf_values,leaf_train_accs)
    ax.plot(leaf_values,leaf_test_accs)
    ax.set_xlabel("Leafs")
    ax.set_ylabel("Score")
    ax.set_title("Decision")
    plt.show()

def decision_tune_depth(X_te, y_te, X_tr, y_tr):
    #anything less than 50
    # depth = [1,5,10,20,50,100,200,400,500,1000]
    # 10 or less
    # depth = [1,5,10,20,50]
    # about 5 leaves is good
    depth = list(range(1,10))
    
    depth_train_accs = []
    depth_test_accs = [] 
    for i in range(len(depth)):
        leaf_tree = DecisionTreeClassifier(max_depth=depth[i],random_state=178)
        fix = Pipeline([('pros',make_preprocessor(data)),('leaf',leaf_tree)])
        fix.fit(X_tr, y_tr)
        depth_train_accs.append(accuracy_score(fix.predict(X_tr), y_tr))
        depth_test_accs.append(accuracy_score(fix.predict(X_te), y_te))  

    fig, ax = plt.subplots()
    ax.plot(depth,depth_train_accs)
    ax.plot(depth,depth_test_accs)
    ax.set_xlabel("Depth")
    ax.set_ylabel("Score")
    ax.set_title("Decision")
    plt.show()


def random_tune_depth(X_te, y_te, X_tr, y_tr):
    # anything past 100, not needed
    # depth = [1,5,10,20,50,100,200,400,500,1000]
    # depth less than 50 
    # depth = [10,20,50,100,125]
    #depth less than 50 
    # depth = [10,20,30,40,50]
    #depth less than 15
    # depth = [5,10,15,20,25,30]
    # might be 8 depth is good
    depth = list(range(1,16))
    random_train_accs = []
    random_test_accs = []    
    for i in range(len(depth)):
        leaf_tree = RandomForestClassifier(max_depth=depth[i],random_state=178)
        fix = Pipeline([('pros',make_preprocessor(data)),('leaf',leaf_tree)])
        fix.fit(X_tr, y_tr)
        random_train_accs.append(accuracy_score(fix.predict(X_tr), y_tr))
        random_test_accs.append(accuracy_score(fix.predict(X_te), y_te))  
    fig2, ax2 = plt.subplots()
    ax2.plot(depth,random_train_accs)
    ax2.plot(depth,random_test_accs)
    ax2.set_xlabel("Depth")
    ax2.set_ylabel("Score")
    ax2.set_title("Random")
    plt.show()

def random_tune_leaf(X_te, y_te, X_tr, y_tr):
    # Narrow one, 200 is good
    # leaf_values = [1,5,10,20,50,100,200,400,500,1000]
    # Narrow two, 200 is good
    # leaf_values = [20,50,100,200,300]
    # narrow to leaf_value of is 100
    # leaf_values = [10,20,30,40,50,60,70,80,90,100]
    #values around 30-40 looks good
    # leaf_values = list(range(25,55))
    leaf_values = list(range(30,41))
    random_train_accs = []
    random_test_accs = []    
    for i in range(len(leaf_values)):
        leaf_tree = RandomForestClassifier(random_state=178, min_samples_leaf=leaf_values[i])
        fix = Pipeline([('pros',make_preprocessor(data)),('leaf',leaf_tree)])
        fix.fit(X_tr, y_tr)
        random_train_accs.append(accuracy_score(fix.predict(X_tr), y_tr))
        random_test_accs.append(accuracy_score(fix.predict(X_te), y_te))  
    fig2, ax2 = plt.subplots()
    ax2.plot(leaf_values,random_train_accs)
    ax2.plot(leaf_values,random_test_accs)
    ax2.set_xlabel("Leafs")
    ax2.set_ylabel("Score")
    ax2.set_title("Random")
    plt.show()






if __name__ == "__main__":
    data = load_raw()
    X_te, y_te = load_split(data, 'val')
    X_tr, y_tr = load_split(data, 'train')
    # random_tune_leaf(X_te, y_te, X_tr, y_tr)
    # random_tune_depth(X_te, y_te, X_tr, y_tr)
    # decision_tune_depth(X_te, y_te, X_tr, y_tr)
    # decision_tune_leaf(X_te, y_te, X_tr, y_tr)
