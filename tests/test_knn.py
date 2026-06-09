from src.knn import KNN
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

def test_sanity_check():
    np.random.seed(42) # seed olmasa her defe run edende ferqli data yaranacaq. 
    # random ededler her defe eyni yaransin

    X_train= np.random.rand(50,3) # ozumuz suni train data yaradiriq 50 row 3 feature
    y_train= np.random.randint(0,2,size=50)
    # 0 ve 1 lerden ibaret her x traindeki her bir row ucun bir label

    X_test = np.random.rand(10,3)
# X_train → modelin öyrənəcəyi data
# y_train → X_train-in cavabları / class-ları
# X_test  → modeldən prediction istədiyimiz yeni data
    my_knn= KNN(k=5, metric="euclidean", task="classification")
    my_knn.fit(X_train,y_train)
    sklearn_knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
    sklearn_knn.fit(X_train,y_train)
    
    my_predictions = my_knn.predict(X_test)
    sklearn_prediction = sklearn_knn.predict(X_test)
    assert np.array_equal(my_predictions,sklearn_prediction)

    my_prob= my_knn.predict_proba(X_test)
    sklearn_prob= sklearn_knn.predict_proba(X_test)

    assert np.allclose(my_prob,sklearn_prob, atol=1e-9) # absolute tolerance icazə verilən maksimum fərq = 0.000000001
    # bezen komputer decimal numberi 0.6000000000000001 bele vere biler