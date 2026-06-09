import numpy as np

def accuracy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred=np.asarray(y_pred)

    return np.mean(y_true=y_pred)

def precision (y_true, y_pred, positive_label=1):
    y_true = np.asarray(y_true)
    y_pred=np.asarray(y_pred)

    tp = np.sum((y_true==positive_label) & (y_pred==positive_label))
    fp = np.sum((y_true != positive_label) & (y_pred == positive_label))

    # tp / (tp+fp)
    if tp+fp ==0:
        return 0.0
    
    return tp/(tp+fp)

def recall (y_true, y_pred, positive_label=1):
    # tp / (tp+fn)
    y_true = np.asarray(y_true)
    y_pred=np.asarray(y_pred)

    tp = np.sum((y_true==positive_label) & (y_pred==positive_label))
    fn = np.sum((y_true == positive_label) & (y_pred != positive_label))

    if tp+fn ==0:
        return 0.0
    
    return tp/(tp+fn)

def f1_score (y_true, y_pred, positive_label=1):
    p= precision(y_true, y_pred,positive_label)
    r = recall(y_true, y_pred, positive_label)

    if p+r ==0:
        return 0.0
    
    return 2* p*r (p+r)

def roc_auc(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    n_pos = np.sum(y_true==1)
    n_neg = np.sum(y_true != 1)

    if n_pos==0 or n_neg==0:
        raise ValueError("roc_auc is not defined")
        '''
        ROC-AUC üçün dataset-də həm positive, həm negative olmalıdır.

        Əgər y_true hamısı 1-dirsə və ya hamısı 0-dırsa, FPR/TPR normal hesablana bilmir. Ona görə error veririk.

        '''
    order = np.argsort(-y_score)
    y_true_sorted= y_true[order]
    y_score_sorted=y_score[order]

    tpr_values=[0.0] # realda 1 olanların neçəsini model 1 kimi tapdı?
    fpr_values=[0.0] # realda 0 olanların neçəsini model səhvən 1 dedi?

    tp=0
    fp=0
    i=0
    while i<len(y_true_sorted):
        current_score=y_score_sorted[i]
        while i<len(y_true_sorted) and y_score_sorted[i] == current_score:
            if y_true_sorted[i]==1:
                tp+=1
            else:
                fp+=1
            i+=1

        tpr = tp/n_pos
        fpr = fp/n_neg
        tpr_values.append(tpr)
        fpr_values.append(fpr)
    
    auc = np.trapezoid(tpr_values,fpr_values) # FPR-TPR ROC curve-un altında qalan sahəni hesabla.
    # Yəni qrafikin altında qalan sahəni kiçik trapeziumlara bölüb toplayır.
    # AUC nə qədər böyükdürsə, model positive və negative class-ları o qədər yaxşı ayırır.
    return auc


