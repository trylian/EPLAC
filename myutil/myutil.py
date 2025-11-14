def args_metric(true_args_list, pred_args_list):
    tp, tn, fp, fn = 0, 0, 0, 0
    # 遍历每个样本计算混淆矩阵
    for true, pred in zip(true_args_list, pred_args_list):
        if true == 1 and pred == 1:
            tp += 1
        elif true == 0 and pred == 1:
            fp += 1
        elif true == 1 and pred == 0:
            fn += 1
        elif true == 0 and pred == 0:
            tn += 1
    if tp + fp == 0:
        pre = tp/(tp + fp + 1e-10)
    else:
        pre = tp/(tp + fp)
    if tp + fn == 0:
        rec = tp/(tp + fn + 1e-10)
    else:
        rec = tp/(tp + fn)
    if pre == 0. and rec == 0.:
        f1 = (2 * pre * rec)/(pre + rec + 1e-10)
    else:
        f1 = (2 * pre * rec)/(pre + rec)
    acc = (tp + tn)/(tp + tn + fp + fn + 1e-10)
    return {'pre': pre, 'rec': rec, 'f1': f1, 'acc': acc}
