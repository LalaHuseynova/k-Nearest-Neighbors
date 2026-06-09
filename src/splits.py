import numpy as np

def stratified_split(X,y,train_frac=0.6, val_frac=0.2, test_frac=0.2, seed=42):
    X=np.asarray(X)
    y= np.asarray(y)
    if not np.isclose(train_frac+val_frac+test_frac,1.0):
        raise ValueError("the sum must equal to 1")
    
    rng = np.random.default_rng(seed)
    train_indices=[]
    val_indices=[]
    test_indices=[]

    classes= np.unique(y)
    # y= [0,1,0,1,1,0] classes = [0,1]
    # Stratified split-də məqsəd class nisbətini qorumaqdır. Ona görə hər class-ı ayrı-ayrı götürürük.

    for cls in classes:
        cls_indices = np.where(y==cls)[0] # meselcun y deki class 0 larin indeksini cixart
        rng.shuffle(cls_indices) # spliti random olmasu ucun
        n_cls= len(cls_indices)
        n_train= int(round(train_frac*n_cls))
        n_val= int(round(val_frac*n_cls))
        n_test= n_cls-n_train-n_val
        train_indices.extend(cls_indices[:n_train])
        val_indices.extend(cls_indices[n_train:n_train+n_val])
        test_indices.extend(cls_indices[n_train+n_val:])
    
    train_indices=np.array(train_indices)
    val_indices=np.array(val_indices)
    test_indices=np.array(test_indices)

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)

    X_train= X[train_indices]
    X_val =X[val_indices]
    X_test = X[test_indices]

    y_train=y[train_indices]
    y_val=y[val_indices]
    y_test=y[test_indices]

    return X_train, X_val, X_test,y_train, y_val, y_test


'''
a = np.array([1, 2, 3])
c = np.asarray(a)

c[0] = 99

print(a)
print(c)
[99 2 3]
[99 2 3]

a = np.array([1, 2, 3])
b = np.array(a)

b[0] = 99

print(a)
print(b)
[1 2 3]
[99 2 3]

'''