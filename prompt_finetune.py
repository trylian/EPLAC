# copied and modified from  https://github.com/yiwang454/prompt_ad_code
from argparse import Namespace

from datasets import load_dataset
from tensorboardX import writer
from tqdm import tqdm
#from openprompt.model.data_utils import PROCESSORS
#import math
import torch

#from evaluate_util import Eval_Data
from input import getData
from myutil import myutil
from myutil.myeval import eval_comp
from myutil.verbalizer_util import expand_label_words
from openprompt.data_utils.utils import InputExample
import argparse
import numpy as np
import pandas as pd
from openprompt import PromptDataLoader, PromptForGeneration
from openprompt.prompts import ManualVerbalizer, ManualTemplate, SoftVerbalizer


from openprompt import PromptForClassification
# from openprompt.utils.logging import logger
from loguru import logger

import time
from datetime import datetime
#from torch.utils.tensorboard import SummaryWriter

from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, classification_report, confusion_matrix, roc_auc_score

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

import json
import itertools
from collections import Counter

import os 
import sys
# # Kill all processes on GPU 6 and 7
# os.system("""kill $(nvidia-smi | awk '$5=="PID" {p=1} p && $2 >= 6 && $2 < 7 {print $5}')""")

'''
Script to run different setups of prompt learning.
'''

# create a args parser with required arguments.
parser = argparse.ArgumentParser("")
# parser.add_argument("--project_root",  default='./')
# parser.add_argument("--logs_root", default='./output/', help="whether to turn off the dropout in the freezed model. Set to true to turn off.")
# parser.add_argument("--off_line_model_dir",default='')
# parser.add_argument("--data_dir",default = "./data/")
# parser.add_argument("--num_epochs",default = 1)
#parser.add_argument("--src_data",default = "participant_all_ccc_transcript_cut") #wl 注释
#parser.add_argument("--src_data",default = "participant_all_ccc_transcript")

#parser.add_argument("--src_data_mult",default = None)
#parser.add_argument("--trg_data",default = True)
#parser.add_argument("--trg_data",default = "adress-train_all")
parser.add_argument("--U",type=float,default = 1.05)
parser.add_argument("--SOURCE_DOMAINS",default=["health and wellbeing"])
parser.add_argument("--TARGET_DOMAINS",default=["picture description"])
parser.add_argument("--N_CTX",type=int,default=0) #context vector size, fo DA
parser.add_argument("--N_DMX",type=int,default=0)#Domain-Specific Context (DSC) to capture unique features of each domain vector size; for DA
parser.add_argument("--da",type=bool,default=True)
parser.add_argument("--CSC",type=bool,default=False,help="class specific context")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--plm_eval_mode", action="store_true", help="whether to turn off the dropout in the freezed model. Set to true to turn off.")
parser.add_argument("--tune_plm",default=True, action="store_true")
parser.add_argument("--freeze_verbalizer_plm", default=False,action = "store_true")
parser.add_argument("--zero_shot",default=True, action="store_true")
parser.add_argument("--few_shot_n", type=int, default =16)
parser.add_argument("--no_training", default=False, action="store_true")
parser.add_argument("--run_evaluation",default=True,action="store_true")
parser.add_argument("--model", type=str, default='bert', help="The plm to use e.g. t5-base, roberta-large, bert-base, emilyalsentzer/Bio_ClinicalBERT")
parser.add_argument("--model_name", type=str, default='bert-base-chinese')
parser.add_argument("--project_root", type=str, help="The project root in the file system, i.e. the absolute path of OpenPrompt")
parser.add_argument("--logs_root", type=str, help="The dir in which project results are stored in, i.e. the absolute path of OpenPrompt")
parser.add_argument("--off_line_model_dir", type=str, help="The dir in which pre-trained model are stored in")
parser.add_argument("--meta", type=int,default=-1,help='whether to ad domain info as meta')
parser.add_argument("--template_id", type=int, default = 0)
parser.add_argument("--template_type", type=str, default ="all")#manual
parser.add_argument("--verbalizer_type", type=str, default ="manual_add")#default ="manual" manual_add
parser.add_argument("--manual_type", type=str, default ="A")
parser.add_argument("--data_dir", type=str)
parser.add_argument("--data_not_saved",default=False,action="store_true")
parser.add_argument("--scripts_path", type=str, default="template/")
parser.add_argument("--max_steps", default=50000, type=int)
parser.add_argument("--plm_lr", type=float, default=1e-05)#1e-05
parser.add_argument("--plm_warmup_steps", type=float, default=5)
parser.add_argument("--prompt_lr", type=float, default=0.5)
parser.add_argument("--warmup_step_prompt", type=int, default=5)
parser.add_argument("--num_epochs", default=10, type=int)
parser.add_argument("--batch_size",default=4, type=int)
parser.add_argument("--trg_batch_size",default=4, type=int)
parser.add_argument("--init_from_vocab", default=True,action="store_true")
# parser.add_argument("--eval_every_steps", type=int, default=100)
parser.add_argument("--soft_token_num", type=int, default=32)
parser.add_argument("--optimizer", type=int, default=0)
parser.add_argument("--gradient_accum_steps", type = int, default = 1)
# parser.add_argument("--dev_run",action="store_true")
parser.add_argument("--gpu_num", type=int, default = 0)
# parser.add_argument("--balance_data", action="store_true") # whether to downsample data to majority class
parser.add_argument("--ce_class_weights",default=True, action="store_true") # whether to apply class weights to cross entropy loss fn
parser.add_argument("--sampler_weights", action="store_true") # apply weights to weighted data sampler
parser.add_argument("--training_size", type=str, default="full") # or fewshot or zero or full
parser.add_argument("--no_ckpt",default=False, type=bool)
parser.add_argument("--last_ckpt", action="store_true",default=True)
parser.add_argument("--crossvalidation", default=False, type=bool)
parser.add_argument("--val_file_dir", default='latest_tmp_dir/five_fold.json', type=str)
parser.add_argument("--val_fold_idx", type=int, default=0)
parser.add_argument("--no_tensorboard", default=True,action="store_true")
parser.add_argument("--part_tuning", action="store_true")
parser.add_argument("--tunable_layernum", type=int, default=0)
parser.add_argument("--pause", action="store_true")
parser.add_argument("--pause_threshold", type=str)
parser.add_argument("--transcription", type=str, default='chas')
parser.add_argument("--asr_format", type=int, default=3)
parser.add_argument("--adrc_label_col", type=int, default=0)
parser.add_argument("--test_data_add",  default=False)#True:attracts add more data
parser.add_argument("--data_type",  type=str, default='abstrct')#abstrct ,aaec
parser.add_argument("--task_num",  type=int, default=2)#abstrct ,aaec



parser.add_argument(
        '--sensitivity',
        default=False,
        type=bool,
        help='Run sensitivity trials - investigating the influence of classifier hidden dimension on performance in frozen plm setting.'
    )

args: Namespace = parser.parse_args()
logger.info(f" arguments provided were: {args}")

from openprompt.utils.reproduciblity import set_seed
set_seed(args.seed)

from openprompt.data_utils.data_sampler import FewShotSampler
from openprompt.plms import load_plm


from transformers import  get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup,get_constant_schedule_with_warmup  # use AdamW is a standard practice for transformer
max_seq_l =512 #1024  for t5-basecauses oom error
torch.cuda.empty_cache()

class_labels = [['A','B'],["supports", "attacks"]]
label_col=['ad','AB42_AB40Positivity','tTau_AB42Positivity','MOCA_impairment','pTau_Positivity']


optimizer=['adamw','adafactor','sgd']
args.optimizer=optimizer[args.optimizer]
adrc_label_col=label_col[args.adrc_label_col]
if args.training_size=='fewshot':
    args.few_shot_n=args.soft_token_num
elif args.training_size=='full':
    args.few_shot_n = 100


domain_col=""


print(domain_col)
#mult=False

#set up variables to add to checkpoint and logs filenames
time_now = str(datetime.now().strftime("%d-%m-%Y--%H-%M"))
raw_time_now = time_now.split('--')[0]
print('crossv')
print(args.crossvalidation)
print(args.batch_size)

version = f"version_{args.seed}"

model_dict = {'bert-base-uncased': os.path.join(args.off_line_model_dir, 'bert-base-uncased'),
            'roberta-base': os.path.join(args.off_line_model_dir, ''),
             args.model_name: os.path.join(args.off_line_model_dir,''),}

print('model path')
print(model_dict[args.model_name])

plm, tokenizer, model_config, WrapperClass = load_plm(args.model, model_dict[args.model_name])

args.logs_root = args.logs_root.rstrip("/") + "/"
args.project_root = args.project_root.rstrip("/") + "/"
result_dir=""
if args.tune_plm == True:
    logger.warning("Unfreezing the plm - will be updated during training")
    freeze_plm = False
    '''if args.part_tuning:
        logger.warning(f"part parameters tuning run!")
        logs_dir = f"{args.logs_root}parttuning/{args.model_name}_temp{args.template_type}{args.template_id}_verb{args.verbalizer_type}_epoch{args.num_epochs}_optim{args.optimizer}_stk{args.soft_token_num}_lr{args.plm_lr}_layernum{args.tunable_layernum}_{args.tune_plm}/{version}"
        ckpt_dir = f"{logs_dir}/checkpoints/"

    else:'''
    logs_dir = f"{args.logs_root}{args.model_name}_temp{args.template_type}{args.template_id}_verb{args.verbalizer_type}_epoch{args.num_epochs}_optim{args.optimizer}_stk{args.soft_token_num}_{args.few_shot_n}_domain{args.meta}_bs{args.batch_size}_prlr{args.prompt_lr}_{args.crossvalidation}/{version}"
    result_dir = f"{args.logs_root}{args.model_name}_temp{args.template_type}{args.template_id}_verb{args.verbalizer_type}_epoch{args.num_epochs}_optim{args.optimizer}_stk{args.soft_token_num}_{args.few_shot_n}_domain{args.meta}_bs{args.batch_size}_prlr{args.prompt_lr}_{args.crossvalidation}"
    ckpt_dir = f"{logs_dir}/checkpoints/"

else:
    logger.warning("Freezing the plm")
    freeze_plm = True
    # we have to account for the slight issue with softverbalizer being wrongly implemented by openprompt
    # here we have an extra agument which will correctly freeze the PLM parts of softverbalizer if set to true
    if args.freeze_verbalizer_plm and args.verbalizer_type == "soft":
        logger.warning("also will be explicitly freezing plm parts of the soft verbalizer")
        if args.sensitivity:
            logger.warning(f"performing sensitivity analysis experiment!")
            logs_dir = f"{args.logs_root}sensitivity/frozen_plm/{args.model_name}_temp{args.template_type}{args.template_id}_frozenverb{args.verbalizer_type}_epoch{args.num_epochs}_optim{args.optimizer}_stk{args.soft_token_num}_{args.few_shot_n}_bs{args.batch_size}_{version}"
            ckpt_dir = f"{logs_dir}/checkpoints/"
        else:
            logs_dir = f"{args.logs_root}frozen_plm/{args.model_name}_temp{args.template_type}{args.template_id}_frozenverb{args.verbalizer_type}_epoch{args.num_epochs}_optim{args.optimizer}_stk{args.soft_token_num}_{args.few_shot_n}_bs{args.batch_size}_/{version}"
            ckpt_dir = f"{logs_dir}/checkpoints/" 

    else:# set checkpoint, logs and params save_dirs    
        if args.sensitivity:
            logger.warning(f"performing sensitivity analysis experiment!")
            logs_dir = f"{args.logs_root}sensitivity/frozen_plm/{args.model_name}_temp{args.template_type}{args.template_id}_verb{args.verbalizer_type}_epoch{args.num_epochs}_optim{args.optimizer}_stk{args.soft_token_num}_{args.few_shot_n}_prlr{args.prompt_lr}_/{version}"
            ckpt_dir = f"{logs_dir}/checkpoints/"
        else:
            # logs_dir = f"{args.logs_root}frozen_plm/t5-large_tempsoft1_verbsoft_full_100/version_0/" #just to check for test

            logs_dir = f"{args.logs_root}frozen_plm/{args.model_name}_temp{args.template_type}{args.template_id}_verb{args.verbalizer_type}_epoch{args.num_epochs}_optim{args.optimizer}_stk{args.soft_token_num}_{args.few_shot_n}_bs{args.batch_size}_prlr{args.prompt_lr}_{args.tune_plm}_cv{args.crossvalidation}_m{mult}_vocab{args.init_from_vocab}/{version}"
            ckpt_dir = f"{logs_dir}/checkpoints/"
            result_dir=f"{args.logs_root}frozen_plm/{args.model_name}_temp{args.template_type}{args.template_id}_verb{args.verbalizer_type}_epoch{args.num_epochs}_optim{args.optimizer}_stk{args.soft_token_num}_{args.few_shot_n}_bs{args.batch_size}_prlr{args.prompt_lr}_{args.tune_plm}_cv{args.crossvalidation}_m{mult}_vocab{args.init_from_vocab}"

# check if the checkpoint and params dir exists

if not os.path.exists(ckpt_dir):
    os.makedirs(ckpt_dir)
if not os.path.exists(logs_dir):
    os.makedirs(logs_dir)
if not os.path.exists(result_dir):
    os.makedirs(result_dir)


# initialise empty dataset

scriptsbase = f"{args.project_root}{args.scripts_path}/"

src_dataset = {}
src_dataset_mult={}



sampler = None

if args.template_type == "manual":
    print(f"manual template selected, with id :{args.template_id}")
    mytemplate = ManualTemplate(tokenizer=tokenizer).from_file(f"{scriptsbase}/manual_template.txt", encodings="utf-8", choice=args.template_id)
elif args.template_type == "all":
    print(f"manual template selected, with id :{args.template_id}")
    mytemplate = ManualTemplate(tokenizer=tokenizer).from_file(f"{scriptsbase}/all_template.txt", encodings="utf-8", choice=args.template_id)
# now set verbalizer
if args.verbalizer_type == "manual" : myverbalizer = ManualVerbalizer(
        classes = class_labels[1],
        label_words={"supports": ['supports'],
                     "attacks": ['attacks']},
        tokenizer = tokenizer,
    )
elif args.verbalizer_type == "manual_add":#Expand Vernacular Words
    myverbalizer = ManualVerbalizer(
        classes=class_labels[1],
        label_words={"supports": expand_label_words("supports"), "attacks": expand_label_words("attacks")},
        tokenizer=tokenizer,
    )
elif args.verbalizer_type == "soft":
    print(f"soft verbalizer selected!")
    myverbalizer = SoftVerbalizer(
            classes = class_labels[1],
            tokenizer = tokenizer,
            model = plm,
            num_classes = len(class_labels[1])
            )
myverbalizer0 = ManualVerbalizer(
        classes = class_labels[0],
        label_words={"A": ['A'],
                     "B": ['B']},
        tokenizer = tokenizer,
    )
verbalizer_list=[]
verbalizer_list.append(myverbalizer0)
verbalizer_list.append(myverbalizer)

src_dataset['train'], src_train_classes_count, src_dataset['test'], src_test_classes_count,src_dataset['validation'], src_src_val_classes_count= getData(args.data_type,args.test_data_add)

if args.ce_class_weights:
    print(args.ce_class_weights)

    if len(src_train_classes_count)==1:
        src_task_class_weights = [src_train_classes_count[0] / src_train_classes_count[i] for i in
                                range(len(class_labels[1]))]
    else:
        src_task_class_weights1 = [src_train_classes_count[1][0] / src_train_classes_count[1][i] for i in
                                range(len(class_labels[1]))]


if args.tune_plm:  # tune the entire plm will use more gpu-memories, thus we should use a smaller batch_size.
    batchsize_t = args.batch_size
    batchsize_e = args.batch_size
    gradient_accumulation_steps = args.gradient_accum_steps
    model_parallelize = False  # if multiple gpus are available, one can use model_parallelize
else:
    batchsize_t = args.batch_size
    batchsize_e = args.batch_size
    gradient_accumulation_steps = args.gradient_accum_steps
    model_parallelize = False


if not os.path.exists(os.path.join(ckpt_dir, 'hparams.txt')):
    with open(os.path.join(ckpt_dir, 'hparams.txt'), 'w') as f:
        json.dump(args.__dict__, f, indent=2)

save_metrics = {"random/metric": 0}
'''if not args.no_tensorboard:
    writer.add_hparams(args.__dict__, save_metrics)
'''
# are we using cuda and if so which number of device
use_cuda = True
if use_cuda:
    cuda_device = torch.device(f'cuda:{args.gpu_num}')
    print(cuda_device)
    print('check 1')
    # print(torch.cuda.mem_get_info())

else:
    cuda_device = torch.device('cpu')
    print('cpu')



print(f"tune_plm value: {args.tune_plm}")
prompt_model = PromptForClassification(plm=plm,template=mytemplate, verbalizer=myverbalizer,verbalizer_list=verbalizer_list, freeze_plm=freeze_plm, plm_eval_mode=args.plm_eval_mode)



if use_cuda:
    prompt_model=  prompt_model.to(cuda_device)

# if doing few shot learning - produce the datasets here:
if args.training_size == "fewshot":
    print('fewshot %d'%(args.few_shot_n))
    logger.warning(f"Will be performing few shot learning.")
# create the few_shot sampler for when we want to run training and testing with few shot learning
    support_sampler = FewShotSampler(num_examples_per_label = args.few_shot_n, also_sample_dev=False)
    src_dataset['train'] = support_sampler(src_dataset['train'], seed=args.seed)


do_training = (not args.no_training)
if do_training:

    logger.warning(f"Do training is True - creating train and validation dataloders!")
    src_train_data_loader = PromptDataLoader(
        dataset = src_dataset['train'],
        tokenizer = tokenizer, 
        template = mytemplate, 
        tokenizer_wrapper_class=WrapperClass,
        max_seq_length=max_seq_l,
        decoder_max_length=3,
        batch_size=args.batch_size,
    )
    test_data_loader = PromptDataLoader(
        dataset = src_dataset['test'],
        tokenizer = tokenizer,
        template = mytemplate,
        tokenizer_wrapper_class=WrapperClass,
        max_seq_length=max_seq_l,
        decoder_max_length=3,
        batch_size=args.batch_size,
    )



    if 'validation'  in src_dataset  :
        src_validation_data_loader = PromptDataLoader(
            dataset = src_dataset['validation'],
            tokenizer = tokenizer,
            template = mytemplate,
            tokenizer_wrapper_class=WrapperClass,
            max_seq_length=max_seq_l,
            decoder_max_length=3,
            batch_size=args.batch_size,
        )

#from transformers import  AdamW, get_linear_schedule_with_warmup,get_constant_schedule_with_warmup  # use AdamW is a standard practice for transformer
#from transformers.optimization import Adafactor, AdafactorSchedule  # use Adafactor is the default setting for T5

#TODO update this to handle class weights for imabalanced datasets
if args.ce_class_weights:
    print("we have some task specific class weights - passing to CE loss")
    logger.warning("we have some task specific class weights - passing to CE loss")
    # get from the class_weight function
    src_task_class_weights1 = torch.tensor(src_task_class_weights1, dtype=torch.float)


    if use_cuda:
       src_task_class_weights1 = src_task_class_weights1.to(cuda_device)

    loss_func = torch.nn.CrossEntropyLoss()
    loss_func1 = torch.nn.CrossEntropyLoss(weight = src_task_class_weights1, reduction = 'mean')

else:
    loss_func = torch.nn.CrossEntropyLoss()

# get total steps as a function of the max epochs, batch_size and len of dataloader
tot_step = args.max_steps
print('plm tune')
print(args.tune_plm)
if args.tune_plm:
    logger.warning("We will be tuning the PLM!") # normally we freeze the model when using soft_template. However, we keep the option to tune plm
    no_decay = ['bias', 'LayerNorm.weight'] # it's always good practice to set no decay to biase and LayerNorm parameters
    if not args.part_tuning:
        if isinstance(prompt_model, torch.nn.DataParallel):
            optimizer_grouped_parameters_plm = [
                {'params': [p for n, p in prompt_model.plm.named_parameters() if (not any(nd in n for nd in no_decay))],
                 'weight_decay': 0.01},
                {'params': [p for n, p in prompt_model.plm.named_parameters() if any(nd in n for nd in no_decay)],
                 'weight_decay': 0.0}
            ]

        else:


            optimizer_grouped_parameters_plm = [
                {'params': [p for n, p in prompt_model.plm.named_parameters() if (not any(nd in n for nd in no_decay))], 'weight_decay': 0.01},
                {'params': [p for n, p in prompt_model.plm.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
            ]
    else:
        tunable_layers = []
        for layer_num in range(12-args.tunable_layernum, 12):
            tunable_layers.append("bert.encoder.layer.{}".format(layer_num))
        tunable_layers.append('cls.predictions')
        if isinstance(prompt_model, torch.nn.DataParallel):

            optimizer_grouped_parameters_plm = [
                {'params': [p for n, p in prompt_model.plm.named_parameters() if (not any(nd in n for nd in no_decay)) and (any(fl in n for fl in tunable_layers))], 'weight_decay': 0.01},
                {'params': [p for n, p in prompt_model.plm.named_parameters() if any(nd in n for nd in no_decay) and (any(fl in n for fl in tunable_layers))], 'weight_decay': 0.0}
            ]
        else:
            optimizer_grouped_parameters_plm = [
                {'params': [p for n, p in prompt_model.plm.named_parameters() if
                            (not any(nd in n for nd in no_decay)) and (any(fl in n for fl in tunable_layers))],
                 'weight_decay': 0.01},
                {'params': [p for n, p in prompt_model.plm.named_parameters() if
                            any(nd in n for nd in no_decay) and (any(fl in n for fl in tunable_layers))],
                 'weight_decay': 0.0}
            ]
    optimizer_plm = torch.optim.AdamW(optimizer_grouped_parameters_plm, lr=args.plm_lr)

    scheduler_plm = get_linear_schedule_with_warmup(
        optimizer_plm, 
        num_warmup_steps=args.plm_warmup_steps, num_training_steps=tot_step)
else:
    logger.warning("We will not be tunning the plm - i.e. the PLM layers are frozen during training")
    optimizer_plm = None
    scheduler_plm = None



optimizer_verb = None
scheduler_verb = None
best_val_epoch=-1
def train(prompt_model, src_train_data_loader,src_train_data_loader_mult=None,trg_train_data_loader=None, mode = "train", ckpt_dir = ckpt_dir):

    # logger.warning(f"cuda current device inside training is: {torch.cuda.current_device()}")
    # set model to train 
    prompt_model.train()

    # set up some counters
    actual_step = 0
    glb_step = 0

    # some validation metrics to monitor
    best=[{
        'best_val_acc':0,
        'best_val_epoch':0,
        'best_f1_w':0,
        'best_f1_e':0,
        'best_macro_w':0,
        'best_macro_e':0
    },{
        'best_val_acc':0,
        'best_val_epoch':0,
        'best_f1_w':0,
        'best_f1_e':0,
        'best_macro_w':0,
        'best_macro_e':0}]

    leave_training = False
    print('num epochs')
    print(args.num_epochs)
    batch_num = len(src_train_data_loader)
    # print('template id')
    # print(args.template_id)
    for epoch in tqdm(range(args.num_epochs)):
        print(f"On epoch: {epoch}")
        tot_loss = 0 
        epoch_loss = 0
        # for step, trg_inputs in enumerate(trg_train_data_loader):
        t0=time.time()
        src_train_loader_iter = iter(src_train_data_loader)

        for step in range(batch_num):

            try:
                src_inputs = next(src_train_loader_iter)

            except StopIteration:
                print('ekhane src')
                print(step)
                #print(len(src_train_loader_iter))
                src_train_loader_iter = iter(src_train_data_loader)
                src_inputs = next(src_train_loader_iter)
            if use_cuda:
                src_inputs = src_inputs.to(cuda_device)
            src_logit_list = prompt_model(src_inputs)
            src_labels = src_inputs.label[:, 0]
            src_logits = src_logit_list[0]
            src_loss = loss_func(src_logits, src_labels)
            loss = src_loss

            if args.task_num == 2:
                src_labels1 = src_inputs.label[:, 1]
                src_logits1 = src_logit_list[1]
                src_loss1= loss_func1(src_logits1, src_labels1)
                #print(src_loss,src_loss1)
                loss = src_loss + src_loss1
            # normalize loss to account for gradient accumulation
            loss = loss / gradient_accumulation_steps

            # propogate backward to calculate gradients
            loss.backward()
            tot_loss += loss.item()

            actual_step+=1

            if actual_step % gradient_accumulation_steps == 0:
                # log loss
                aveloss = tot_loss/(step+1)

                # clip grads            
                torch.nn.utils.clip_grad_norm_(prompt_model.parameters(), 1.0)
                glb_step += 1
                # print('check 8')
                # torch.cuda.mem_get_info()
                # backprop the loss and update optimizers and then schedulers too
                # plm
                if optimizer_plm is not None:
                    optimizer_plm.step()
                    optimizer_plm.zero_grad()
                # print('check 9')
                # torch.cuda.mem_get_info()
                if scheduler_plm is not None:
                    scheduler_plm.step()
                if optimizer_verb is not None:
                    optimizer_verb.step()
                    optimizer_verb.zero_grad()
                if scheduler_verb is not None:
                    scheduler_verb.step()

                # check if we are over max steps
                if glb_step > args.max_steps:
                    logger.warning("max steps reached - stopping training!")
                    leave_training = True
                    break
                #print('check 10')
                #torch.cuda.mem_get_info()
        epoch_loss = tot_loss / (len(src_train_data_loader) )
        print("{} sec. for each epoch".format(time.time() - t0))


        # run a run through validation set to get some metrics
        if args.crossvalidation:
            val_loss, val_acc, val_prec_weighted, val_prec_macro, val_recall_weighted,val_recall_macro, val_f1_weighted,val_f1_macro, val_auc_weighted,val_auc_macro = evaluate(prompt_model, trg_validation_data_loader, epoch=epoch,mode='validation')
        else:
            eval_data_list=evaluate(prompt_model, test_data_loader, epoch=epoch,mode='test')
        for i in range(args.task_num):

            print("num {},Epoch {}, train loss: {}, valid loss:{}, valid acc:{} ,valid f1:{} ,val_f1_macro{}".format(i,epoch, epoch_loss,eval_data_list[i]['val_loss'],eval_data_list[i]['acc'],eval_data_list[i]['f1_w'],eval_data_list[i]['f1_macro']), flush=True)

         # save checkpoint if validation accuracy improved
            if eval_data_list[i]['acc'] > best[i]['best_val_acc']:
                # only save ckpts if no_ckpt is False - we do not always want to save - especially when developing code

                best[i]['best_val_acc'] = eval_data_list[i]['acc']
                best[i]['best_val_epoch']=epoch
            if eval_data_list[i]['f1_w'] > best[i]['best_f1_w']:
                best[i]['best_f1_w'] = eval_data_list[i]['f1_w']
                best[i]['best_f1_e'] = epoch
                torch.save(prompt_model.state_dict(), os.path.join(ckpt_dir, "best-checkpoint.ckpt"))

            if eval_data_list[i]['macro_w']>best[i]['best_macro_w']:
                best[i]['best_macro_w'] = eval_data_list[i]['macro_w']
                best[i]['best_macro_e'] = epoch
            if glb_step > args.max_steps:
                leave_training = True
                break
    
            if leave_training:
                logger.warning("Leaving training as max steps have been met!")
                break
    for i in range(args.task_num):
        print(f"best_val:{best[i]['best_val_acc']},best_epoch:{best[i]['best_val_epoch']},best_f1_w:{best[i]['best_f1_w']}、{best[i]['best_f1_e']},best_macro:{best[i]['best_macro_w']}、{best[i]['best_macro_e']}")


# %%
def get_attention_weight(attention_scores,text_mask):
    # Extract attention scores with shape (batch_size, num_heads, sequence_length, sequence_length)
    # attention_scores = outputs['attentions']

    # grab attention from final layer of the model
    attention = attention_scores[-1]

    # this subsets the attention matrix to size `(12, n_query_tokens, n_response_tokens)`
    # this has to be a for loop because the values of `n_query_tokens` and `n_response_tokens` will be different for different batch items
    bs = attention.shape[0]
    extracted_attentions = []
    for i in range(bs):
        # q_mask = query_mask[i]
        t_mask = text_mask[i]

        masked_attention = attention[i, :, t_mask, :][:, :, t_mask]

        # extracted_attentions.append(masked_attention)
        # average over number of heads and query tokens
        extracted_attentions.append(torch.mean(masked_attention, (0,1)).detach().numpy().flatten())


    # grab attention submatrix for first batch item, as an example
    # extracted_attention = extracted_attentions[0]

    # average over number of heads and query tokens
    # mean_attentions = torch.mean(extracted_attention, (0, 1)).detach().numpy().flatten()
    return extracted_attentions



def evaluate(prompt_model, dataloader, mode = "validation", class_labels = class_labels, epoch=None):
    print('evaluating in %s mode'%(mode))
    prompt_model.eval()

    tot_loss = 0
    allpreds = []
    alllabels = []
    #record logits from the the model
    alllogits = []
    # store probabilties i.e. softmax applied to logits
    allscores = []
    f1_w=0
    macro_w=0
    allids = []
    attentions=[]
    eval_data = []
    eval_data_total = []
    eval_datas0 = {
        'tol_loss': 0,
        'alllabels': [],
        'allids': [],
        'alllogits': [],
        'allscores': [],
        'allpreds': []
    }
    eval_datas1 = {
        'tol_loss': 0,
        'alllabels': [],
        'allids': [],
        'alllogits': [],
        'allscores': [],
        'allpreds': []
    }
    eval_data.append(0)
    eval_data_total.append(eval_datas0)
    if args.task_num == 2:
        eval_data_total.append(eval_datas1)
        eval_data.append(0)
    with torch.no_grad():
        for step, inputs in enumerate(dataloader):
            if use_cuda:
                inputs = inputs.to(cuda_device)
                logits = prompt_model(inputs)
                labels = inputs.label[:, 0].to(torch.int64)
                eval_data[0] = eval_comp(labels, logits[0], class_labels)
                eval_data[0]['allids'] = inputs['guid'].tolist()
                eval_data[0]['tol_loss'] = loss_func(logits[0], labels).item()
                if args.task_num == 2:
                    labels1 = inputs.label[:, 1].to(torch.int64)
                    eval_data[1] = eval_comp(labels1, logits[1], class_labels)
                    eval_data[1]['allids'] = inputs['guid'].tolist()
                    eval_data[1]['tol_loss'] = loss_func1(logits[1], labels).item()
                #to get the attention weights


            for i in range(args.task_num):
                eval_data_total[i]['tol_loss']+=eval_data[i]['tol_loss']
                eval_data_total[i]['alllabels'].extend(eval_data[i]['alllabels'])
                eval_data_total[i]['allids'].extend(eval_data[i]['allids'])
                eval_data_total[i]['alllogits'].extend(eval_data[i]['alllogits'])
                eval_data_total[i]['allscores'].extend(eval_data[i]['allscores'])
                eval_data_total[i]['allpreds'].extend(eval_data[i]['allpreds'])

    return_data=[]
    for i in range(args.task_num):
        return_data.append({
            'val_loss': eval_data_total[i]['tol_loss']/len(dataloader),
            'acc':balanced_accuracy_score(eval_data_total[i]['alllabels'], eval_data_total[i]['allpreds']),
            'f1_weighted' :f1_score(eval_data_total[i]['alllabels'], eval_data_total[i]['allpreds'], average='weighted'),
            'f1_macro' :f1_score(eval_data_total[i]['alllabels'], eval_data_total[i]['allpreds'], average='macro'),
            'prec_weighted' : precision_score(eval_data_total[i]['alllabels'], eval_data_total[i]['allpreds'], average='weighted'),
            'prec_macro' : precision_score(eval_data_total[i]['alllabels'], eval_data_total[i]['allpreds'], average='macro')
        })


    epoch_dir = os.path.join(ckpt_dir, "epoch{}".format(epoch))
    if not os.path.exists(epoch_dir):
        os.makedirs(epoch_dir)
    # if we are doing final evaluation on test data - save labels, pred_labels, logits and some plots
    if mode == 'test':
        assert epoch != None
        for i in range(args.task_num):
            cr = classification_report(eval_data_total[i]['alllabels'], eval_data_total[i]['allpreds'],
                                       output_dict=True)
            ma = myutil.args_metric(eval_data_total[i]['alllabels'], eval_data_total[i]['allpreds'])
            return_data[i]['f1_w'] = ma['f1']
            return_data[i]['macro_w'] = cr['macro avg']['f1-score']
            print(i, 'classification_report ')
            print(classification_report(eval_data_total[i]['alllabels'], eval_data_total[i]['allpreds']))
            test_report_df = pd.DataFrame(cr).transpose()
            test_report_name = "test_class_report_last" + str(i) + ".csv"
            test_results_name = "test_results_last" + str(i) + ".csv"
            test_report_df.to_csv(os.path.join(ckpt_dir, test_report_name), index=False)
            pd.DataFrame(eval_data_total).to_csv(os.path.join(epoch_dir, test_results_name), index=False)
    if mode == 'last':
        for i in range(args.task_num):
            cr = classification_report(eval_data_total[i]['alllabels'], eval_data_total[i]['allpreds'], output_dict=True)
            ma = myutil.args_metric(eval_data_total[i]['alllabels'], eval_data_total[i]['allpreds'])
            return_data[i]['f1_w']=ma['f1']
            return_data[i]['macro_w'] =  cr['macro avg']['f1-score']
            print(i,'classification_report ')
            print(classification_report(eval_data_total[i]['alllabels'], eval_data_total[i]['allpreds']))
            test_report_df = pd.DataFrame(cr).transpose()
            test_report_name = "test_class_report_last" + str(i) + ".csv"
            test_results_name = "test_results_last" + str(i)  + ".csv"
            test_report_df.to_csv(os.path.join(ckpt_dir, test_report_name), index=False)
            pd.DataFrame(eval_data_total).to_csv(os.path.join(ckpt_dir, test_results_name), index=False)


    assert args.part_tuning == False
    if (mode == 'validation') and (epoch >= 0) and (epoch < 10):
        print('calculating validation result')   
        assert epoch != None

        logger.warning(f"mode was: {mode} so will be saving evaluation results to file!")

        # save to dict
        test_report = classification_report(alllabels, allpreds, target_names=class_labels, output_dict=True)
        # now to file
        test_report_df = pd.DataFrame(test_report).transpose()
        if args.crossvalidation:
            test_report_name = "test_class_report_cv{}_fold{}.csv".format(run_idx, args.val_fold_idx)
            test_results_name = "test_results_cv{}_fold{}.csv".format(run_idx, args.val_fold_idx)
            figure_name = "test_cm_cv{}_fold{}.png".format(run_idx, args.val_fold_idx)
        else:
            if args.transcription in ['cnntdnn', 'fusionshujie', "sys14_26.4", "sys18_25.9"]: #"cnntdnn":
                test_report_name = "test_{}_{}_class_report.csv".format(args.transcription, args.asr_format)
                test_results_name = "test_{}_{}_results.csv".format(args.transcription, args.asr_format)
                figure_name = "test_{}_{}_cm.png".format(args.transcription, args.asr_format)
            elif args.transcription == "chas":
                test_report_name = "test_class_report.csv"
                test_results_name = "test_results.csv"
                figure_name = "test_cm.png"
            else:
                NotImplemented
        if '/' in args.model_name:
            modelname=args.model_name.split('/')[1]
        else:
            modelname=args.model_name

        test_report_df.to_csv(os.path.join(epoch_dir, test_report_name), index = False)
        print('resulst saved in %s'%(epoch_dir))
        print(test_report_df)

        # save logits etc
        
        results_dict = {}
        results_dict['id'] = allids
        results_dict['labels'] = alllabels
        results_dict['pred_labels'] = allpreds
        results_dict['logits'] = alllogits
        results_dict['probas'] = allscores
        # save dataframe and to csv
        pd.DataFrame(results_dict).to_csv(os.path.join(epoch_dir, test_results_name), index =False)

        if args.last_ckpt:
           torch.save(prompt_model.state_dict(),os.path.join(epoch_dir, "checkpoint.ckpt"))
    return return_data
    #return val_loss, acc, prec_weighted, prec_macro, f1_weighted, f1_macro,f1_w,macro_w
    #return val_loss, acc, prec_weighted, prec_macro, recall_weighted, recall_macro, f1_weighted, f1_macro, roc_auc_weighted, roc_auc_macro


# TODO - add a test function to load the best checkpoint and obtain metrics on all test data. Can do this post training but may be nicer to do after training to avoid having to repeat.

def test_evaluation(prompt_model, ckpt_dir, dataloader, epoch_num=None):
    # once model is trained we want to load best checkpoint back in and evaluate on test set - then log to tensorboard and save logits and few other things to file?

    # first load the state_dict using the ckpt_dir of the best model i.e. should be best-checkpoint.ckpt found in the ckpt_dir
    loaded_model = torch.load(os.path.join(ckpt_dir, "best-checkpoint.ckpt"))
    prompt_model.load_state_dict(state_dict = loaded_model)
    # print("cuda_device", cuda_device)
    if use_cuda:
        prompt_model.to(cuda_device)

    # then run evaluation on test_dataloader

    if args.last_ckpt:
        eval_data_list= evaluate(prompt_model,dataloader = dataloader,mode = 'validation',  epoch=epoch_num)
    else:
        eval_data_list= evaluate(prompt_model,dataloader = dataloader,mode = 'test',  epoch=epoch_num)


        # # add cm to tensorboard
        # writer.add_figure("test/Confusion_Matrix", cm_figure, 0)
    return eval_data_list

def last_epoch_evaluation(prompt_model, ckpt_dir, test_data_loader):

    # then run evaluation on test_dataloader

    test_loss, test_acc, test_prec_weighted, test_prec_macro, test_recall_weighted,test_recall_macro, test_f1_weighted,test_f1_macro, test_auc_weighted,test_auc_macro = evaluate(prompt_model,
                                                                                                                    mode = 'last', dataloader = test_data_loader)


# nicer plot
def plot_confusion_matrix(cm, class_names):
    """
    Returns a matplotlib figure containing the plotted confusion matrix.
    
    Args:
       cm (array, shape = [n, n]): a confusion matrix of integer classes
       class_names (array, shape = [n]): String names of the integer classes
    credit: https://towardsdatascience.com/exploring-confusion-matrix-evolution-on-tensorboard-e66b39f4ac12
    """

   
    font = FontProperties()
    font.set_family('serif')
    font.set_name('Times New Roman')
    font.set_style('normal')

    figure = plt.figure(figsize=(8, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f"Confusion matrix: ADReSS")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    
    # Normalize the confusion matrix.
    cm = np.around(cm.astype('float') / cm.sum(axis=1)[:, np.newaxis], decimals=2)
    
    # Use white text if squares are dark; otherwise black.
    threshold = cm.max() * 0.90
    
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        color = "white" if cm[i, j] > threshold else "black"
        plt.text(j, i, cm[i, j], horizontalalignment="center", color=color)
        
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    # figure.savefig(f'experiments/{model}/test_mtx.png')

    return figure


# if refactor this has to be run before any training has occured
if args.zero_shot:
    logger.info("Obtaining zero shot performance on test set!")
    eval_data_list = evaluate(prompt_model, test_data_loader, mode='last')
    print("zero_shot0 ,zero_acc:",eval_data_list[0]['val_loss'],"zero_prec_macro:",eval_data_list[0]['prec_weighted'],"zero_f1_macro:",eval_data_list[0]['f1_macro'],"f1_w:",eval_data_list[0]['f1_w'],"macro_w:",eval_data_list[0]['macro_w'])
    if args.task_num==2:
        print("zero_shot0 ,zero_acc:",eval_data_list[1]['val_loss'],"zero_prec_macro:",eval_data_list[1]['prec_weighted'],"zero_f1_macro:",eval_data_list[1]['f1_macro'],"f1_w:",eval_data_list[1]['f1_w'],"macro_w:",eval_data_list[1]['macro_w'])

# run training

logger.warning(f"do training : {do_training}")
print('start')
if do_training:
    logger.warning("Beginning full training!")
    train(prompt_model, src_train_data_loader=src_train_data_loader,trg_train_data_loader=src_train_data_loader, mode="train", ckpt_dir=ckpt_dir)
    torch.cuda.empty_cache()

elif not do_training:
    logger.warning("No training will be performed!")

# run on test set if desired

if args.run_evaluation:
    logger.warning("Running evaluation on test set using best checkpoint!")
    print('seed', args.seed)
    for epoch_num in [best_val_epoch]:
        eval_data_list=test_evaluation(prompt_model, ckpt_dir, test_data_loader, epoch_num)
        result=("acc:"+str(eval_data_list[0]['val_loss'])+",prec_macro:"+str(eval_data_list[0]['prec_weighted'])+",f1_macro:"
                +str(eval_data_list[0]['f1_macro'])+",f1_w:"+str(eval_data_list[0]['f1_w'])+",macro_w:"+str(eval_data_list[0]['macro_w'])+'\n')
        if args.task_num == 2:
            result+=("acc:"+str(eval_data_list[1]['val_loss'])+",prec_macro:"+str(eval_data_list[1]['prec_weighted'])+",f1_macro:"
                +str(eval_data_list[1]['f1_macro'])+",f1_w:"+str(eval_data_list[1]['f1_w'])+",macro_w:"+str(eval_data_list[1]['macro_w'])+'\n\n')
        with open(result_dir+"/"+'result_'+adrc_label_col+'.txt', 'a+') as run_write:
            run_write.write(result)


# write the contents to file
if not args.no_tensorboard:
    writer.flush()
