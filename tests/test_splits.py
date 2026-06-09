import numpy as np
from sklearn.model_selection import train_test_split

from src.splits import stratified_split

def test_stratified_split():
    np.random.seed(42)
    X=np.random.rand(1000,5)

    y=np.array([0]*700 + [1]*300)

    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(
        X, y,
        train_frac=0.6,
        val_frac=0.2,
        test_frac=0.2,
        seed=42
    )
    original_ratio = np.mean(y==1)
    assert abs(np.mean(y_train==1)-original_ratio) <= 0.005
    assert abs(np.mean(y_val==1)-original_ratio) <= 0.005
    assert abs(np.mean(y_test==1)-original_ratio) <= 0.005

def test_stratified_split_against_sklearn():
    np.random.seed(42)
    X= np.random.rand(1000,5)

    y= np.array([0]*700+ [1]*300)
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(
        X, y,
        train_frac=0.6,
        val_frac=0.2,
        test_frac=0.2,
        seed=42
    )

    X_train_sk, X_temp_sk, y_train_sk, y_temp_sk = train_test_split(
        X,
        y,
        train_size=0.6,
        random_state=42,
        stratify=y
    )
    X_val_sk, X_test_sk, y_val_sk, y_test_sk = train_test_split(
        X_temp_sk,
        y_temp_sk,
        test_size=0.5,
        random_state=42,
        stratify=y_temp_sk
    )
    assert X_train.shape==X_train_sk.shape
    assert X_val.shape==X_val_sk.shape
    assert X_test.shape==X_test_sk.shape

    assert np.allclose(np.mean(y_train == 1), np.mean(y_train_sk == 1), atol=0.005)
    assert np.allclose(np.mean(y_val == 1), np.mean(y_val_sk == 1), atol=0.005)
    assert np.allclose(np.mean(y_test == 1), np.mean(y_test_sk == 1), atol=0.005)
# Python ilə pytest-i işə sal və tests/test_splits.py faylındakı testləri yoxla.
'''
assert-lər doğrudur? → test passed
assert-lər səhvdir? → test failed
'''