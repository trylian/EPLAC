# Argument classification method based on prompt learning


## Environment
- ipdb==0.13.9
- nltk==3.8.1
- numpy==1.21.5
- pandas==1.3.5
- pattern==3.6
- scikit_learn==1.0.2
- tensorboardX==2.5.1
- torch==1.9.1
- torch_geometric==2.3.1
- tqdm==4.66.1
- transformers==4.18.0

The other packages needed is shown in requirement.txt .



## Data
We support `AAEC`, and `AbstRCT`.

### Original data
Our preprocessing mainly adapts https://github.com/hitachi-nlp/graph_parser released scripts. We deeply thank the contribution from the authors of the paper.

1. Get original data by https://github.com/hitachi-nlp/graph_parser, and arrange according to the following path:

myutil
├── aaec
│     ├── aaec_essay_dev.mrp
│     ├── aaec_essay_test.mrp
│     └── aaec_essay_train.mrp
└── abstrct
      ├── abstRCT_dev.mrp
      ├── abstRCT_test.mrp
      └── abstRCT_train.mrp




2. generate data  dev.json、test.json、train.json

Run  `./myutil/data_util/aaec_arc.py` and `sh ./myutil/data_util/abstract_arc.py`.

The above scripts will generate processed data in `/myutil/aaec/` and `.myutil/abstrct/`.



## Training and Evaluating
Run `python3  ./prompt_finetune.py`


## Citation

If you find that the code is useful in your research, please consider citing our paper.

