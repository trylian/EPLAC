import json
import os

from soupsieve.util import lower
import data_util


def read_mrp(essay_mrp,label_type):
    global j
    tops = []
    for node in essay_mrp['nodes']:
        out_edges = [e for e in essay_mrp['edges'] if e['source'] == node['id']]
        if not out_edges:
            tops.append(node['id'])
    contents = []
    nodes_id = [node['id'] for node in essay_mrp['nodes']]
    j=0
    if label_type == 2:
        for edge in essay_mrp['edges']:
            if edge['source'] in nodes_id and edge['target'] in nodes_id:
                if j % 2 == 0:
                    content = {
                        "id": essay_mrp['id'].replace('essay', '') + str(j),
                        # "input": essay_mrp['input'],
                        "text_a": essay_mrp['input'][
                                  essay_mrp['nodes'][edge['source']]['anchors'][0]['from']:
                                  essay_mrp['nodes'][edge['source']]['anchors'][-1]['to'] + 1],
                        "text_b": essay_mrp['input'][
                                  essay_mrp['nodes'][edge['target']]['anchors'][0]['from']:
                                  essay_mrp['nodes'][edge['target']]['anchors'][-1]['to'] + 1],
                        "label": [0, 0 if lower(edge['label'][3:]) == "support" else 1]
                    }
                else:
                    content = {
                        "id": essay_mrp['id'].replace('essay', '')+str(j),
                        # "input": essay_mrp['input'],
                        "text_a": essay_mrp['input'][
                                  essay_mrp['nodes'][edge['target']]['anchors'][0]['from']:
                                  essay_mrp['nodes'][edge['target']]['anchors'][-1]['to'] + 1],
                        "text_b": essay_mrp['input'][
                                  essay_mrp['nodes'][edge['source']]['anchors'][0]['from']:
                                  essay_mrp['nodes'][edge['source']]['anchors'][-1]['to'] + 1],
                        "label": [1, 0 if lower(edge['label'][3:]) == "support" else 1]

                    }
                contents.append(content)
                print(j)
                j = j + 1
    else:
        for edge in essay_mrp['edges']:
            if edge['source'] in nodes_id and edge['target'] in nodes_id:
                content = {
                    "id": essay_mrp['id'].replace('essay', '') + str(j),
                    # "input": essay_mrp['input'],
                    "text_a": essay_mrp['input'][
                              essay_mrp['nodes'][edge['source']]['anchors'][0]['from']:
                              essay_mrp['nodes'][edge['source']]['anchors'][-1]['to'] + 1],
                    "text_b": essay_mrp['input'][
                              essay_mrp['nodes'][edge['target']]['anchors'][0]['from']:
                              essay_mrp['nodes'][edge['target']]['anchors'][-1]['to'] + 1],
                    "label": 0 if lower(edge['label'][3:]) == "support" else 1
                }
                contents.append(content)
    return contents

def get_data(dataset_type,label_type):
    mrp_file_path = os.path.join("../abstrct/",'abstrct_' +dataset_type+ '.mrp')  # 请替换为你的文件路径
    # 读取MRP文件并将每个字典添加到列表中
    with open(mrp_file_path, 'r', encoding='utf-8') as file:
        mrp_list = [json.loads(line.strip()) for line in file]

    contents=[]
    for essay_mrp in mrp_list:
        contents.extend(read_mrp(essay_mrp,label_type))
    data_util.dump_jsonl(fpath=os.path.join("../abstrct/",f'{dataset_type}.json'), jsonl=contents)

if __name__ == '__main__':
    #get_data(dataset_type='dev',label_type=2)#label_type,1:only one label ,2:two labels
    get_data(dataset_type='test',label_type=2)#label_type,1:only one label ,2:two labels
    #get_data(dataset_type='train',label_type=2)#label_type,1:only one label ,2:two labels

