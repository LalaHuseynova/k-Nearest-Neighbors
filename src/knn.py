import numpy as np

class KNN: # knn de biz train ve test pointler arasida distance i hesbalayacgaiq
    def __init__( # __init__ class yaranan kimi avtomatik işləyən funksiyadır.
            self, 
            k: int =5,
            metric: str="euclidean",
            q: float=2.0,
            task: str="classification",
            weights: str="uniform" # Bütün qonşular eyni çəkidədir.
            # distance olsaydi Yaxın qonşunun səsi daha güclü olur.
    )-> None:
        self.k=k
        self.metric=metric
        self.q=q
        self.task=task
        self.weights=weights
        
    def fit (self, X: np.ndarray, y:np.ndarray) -> "KNN": # training data saxlayir 
        self.X_train=X
        self.y_train=y
        self.classes_ = np.unique(y)
        return self
    

    def _compute_distance(self, X:np.ndarray)-> np.ndarray:
        diff= X[:,None,:] - self.X_train[None,:,:]
         # Sonra NumPy broadcasting edir:
          # (m, 1, p) - (1, n, p)  →  (m, n, p)

        # sqrt(sum((x - y)^2))
        if self.metric =="euclidean":
            distances = np.sqrt(np.sum(diff**2, axis=2))

       # sum(|x - y|)
        elif self.metric == "manhattan":
            distances = np.sum(np.abs(diff), axis=2)

        #(sum(|x - y|^q))^(1/q)
        elif self.metric == "minkowski":
            distances = np.sum(np.abs(diff)** self.q, axis=2) ** (1/self.q)
        else:
            raise ValueError("should be euclidean, manhattan, minkowski")

        return distances
    # axis=1 → hər row-un içində hesabla
    def predict(self, X:np.ndarray)-> np.ndarray:
        distances= self._compute_distance(X) # test ve train arasindaki butun distancelari verir
        k_indices= np.argsort(distances,axis=1)[:,:self.k] # sort edende arraylerin deyerini yo indexlerini saxlayir
        k_neighbor_labels= self.y_train[k_indices]
        if self.task == "classification":
            predictions = []

            for labels in k_neighbor_labels:
                counts = []
                for cls in self.classes_:
                    counts.append(np.sum(labels == cls))

                prediction = self.classes_[np.argmax(counts)]
                predictions.append(prediction)

            return np.array(predictions)
        elif self.task == "regression":
            return np.mean(k_neighbor_labels,axis=1)
        
        else:
            raise ValueError("should be c" \
            "lassification or regression")
        
    def predict_proba(self, X:np.ndarray) ->np.ndarray:
        if self.task != "classification":
            raise ValueError("must be only classification")
    
        distances= self._compute_distance(X)
        k_indices = np.argsort(distances, axis=1)[:,:self.k]
        k_neighbors_labels= self.y_train[k_indices]

        probabilities = np.zeros((X.shape[0], len(self.classes_)))

        for i, labels in enumerate(k_neighbors_labels):
            for j, cls in enumerate(self.classes_):
                probabilities[i,j]= np.sum(labels==cls)/ self.k

        return probabilities