import torch
def eval_comp(labels,logits,class_labels):

    # print(loss)

    # add labels to list
    alllabels=labels.cpu().tolist()


    # add logits to list
    alllogits=logits.cpu().tolist()
    # use softmax to normalize, as the sum of probs should be 1
    # if binary classification we just want the positive class probabilities
    if len(class_labels) > 2:
        allscores=torch.nn.functional.softmax(logits, dim=-1).cpu().tolist()
    else:
        allscores=torch.nn.functional.softmax(logits, dim=-1)[:, 1].cpu().tolist()

    # add predicted labels
    allpreds=torch.argmax(logits, dim=-1).cpu().tolist()
    eval_data= {
        'alllabels':alllabels,
        'alllogits':alllogits,
        'allscores':allscores,
        'allpreds':allpreds
    }
    return eval_data