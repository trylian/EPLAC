import json
from collections import Counter
from openprompt.data_utils.utils import InputExample
def create_input_example(org_data):
    data_list=[]
    label_list=[]
    label_list1=[]
    count=[]
    for i, data in enumerate(org_data):
        input_example = InputExample(text_a=data['text_a'], text_b=data['text_b'], label=data['label'], guid=i)
        data_list.append(input_example)
        if len(data['label']) == 1:
            label_list.append(data['label'])
        else:
            label_list.append(data['label'][0])
            label_list1.append(data['label'][1])
    if label_list1==[]:
        count=Counter(label_list)
    else:
        count.append(Counter(label_list))
        count.append(Counter(label_list1))
    return data_list,count

def getData(data_type,test_data_add,task_num=2):
    data_train=[]
    data_test=[]
    ae_data_dev = []
    ab_data_dev = []
    moredata1=[]
    moredata2=[]
    moredata3=[]
    if data_type=='abstrct':
        with open('myutil/abstrct/train.json', 'r', encoding='utf-8') as file:
            for line in file:
                data_train.append(json.loads(line))
        with open('myutil/abstrct/test.json', 'r', encoding='utf-8') as file:
            for line in file:
                data_test.append(json.loads(line))
        with open('myutil/abstrct/dev.json', 'r', encoding='utf-8') as file:
            for line in file:
                ab_data_dev.append(json.loads(line))
    elif data_type=='aaec':
        with open('myutil/aaec/train.json', 'r', encoding='utf-8') as file:
            for line in file:
                data_train.append(json.loads(line))
        with open('myutil/aaec/test.json', 'r', encoding='utf-8') as file:
            for line in file:
                data_test.append(json.loads(line))
        with open('myutil/aaec/dev.json', 'r', encoding='utf-8') as file:
            for line in file:
                ae_data_dev.append(json.loads(line))
    if test_data_add: #if true,deepseek add attracts data to test database
        moredata1.extend(getmoredata('myutil/AI Ethics_content.json',task_num))
        moredata2.extend(getmoredata('myutil/Climate Policy_content.json',task_num))
        moredata3.extend(getmoredata('myutil/Education Reform_content.json',task_num))
    #data_test=[row for row in data_train if row['label']==1]+data_test
    #data_test = [row for row in ae_data_test if row['label'] == 1] + ab_data_test+ [row for row in ae_data_train if row['label'] == 1]
    data_test = data_test+moredata1+moredata2+moredata3
    dataset, count_labels = create_input_example(data_train)
    dataset_test, count_labels_test =create_input_example(data_test)
    return dataset, count_labels, dataset_test, count_labels_test, dataset, count_labels

def getmoredata(file,task_num):
    moredata=[]
    i=0
    with open(file, 'r', encoding='utf-8') as file:
        for line in file:
            if i%2==0 and task_num==2:
                moredata.append(json.loads(line))
                line_json=json.loads(line)
                temp = line_json['text_a']
                line_json['text_a']=line_json['text_b']
                line_json['text_b']=temp
                line_json['label'][0]=1
            moredata.append(line_json)
            i+=1
    return moredata

