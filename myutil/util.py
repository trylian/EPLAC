from collections import Counter

import numpy as np
import torch
from datasets import load_dataset

from openprompt.data_utils import InputExample

#dataset_sents = load_dataset("csv", data_files="../data_sents_chinese.txt", sep="  ", names=["text", "labels"])
#dataset_sents=dataset_sents['train'].train_test_split(0.2)
def create_input_example(org_data):
    data_list=[]
    label_list=[]
    i=0
    for labels, data,title in zip(org_data['labels'], org_data['text'],org_data['title']):
        input_example = InputExample(text_a=data, text_b=title, label=labels, guid=i)
        data_list.append(input_example)
        label_list.append(labels)
        i=i+1
    return data_list,Counter(label_list)
def do_acc(preds, labels):
    #preds = torch.cat(loss1s, dim=0)
    #labels = torch.cat(labels, dim=0)
    t_c = 0
   # a = np.zeros((8, 8))
    l = len(preds)
    for i in range(l):
        #p = preds[i].cpu().argmax().numpy()
       # r = int(labels[i].cpu().numpy())
        #a[r][p] += 1
        if preds[i] == labels[i]:
            t_c += 1
    accuracy = t_c / l
    return accuracy