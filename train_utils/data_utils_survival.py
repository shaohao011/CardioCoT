from monai.transforms import Compose
from monai.data import (DataLoader,CacheDataset)
from monai import transforms
import random
import os
from torch.utils.data import WeightedRandomSampler
from torch.utils.data.distributed import DistributedSampler as Sampler
from local_codes.creat_new_dst import CustomizedMonaiDataset
from utils.sample import DistributedWeightedRandomSampler
from train_utils.transforms import *
from train_utils.dataset import *
from collections import defaultdict
from transformers import AutoTokenizer
import pandas as pd 

    
# def get_item_by_id(data_list,id):

def check_data_cross(training, validation, test):
    train_ids = {item["ID"] for item in training}
    val_ids = {item["ID"] for item in validation}
    test_ids = {item["ID"] for item in test}
    
    train_val_intersection = train_ids.intersection(val_ids)
    if train_val_intersection:
        print("train and val overlap")
        print("overlap ID:", train_val_intersection)
        print("overlap item:")
        for item in training:
            if item["ID"] in train_val_intersection:
                print(item)
        for item in validation:
            if item["ID"] in train_val_intersection:
                print(item)
        raise ValueError
    
    train_test_intersection = train_ids.intersection(test_ids)
    if train_test_intersection:
        print("train test overlap！")
        print("overlap ID:", train_test_intersection)
        print("overlap item:")
        for item in training:
            if item["ID"] in train_test_intersection:
                print(item)
        for item in test:
            if item["ID"] in train_test_intersection:
                print(item)
        raise ValueError
    
    val_test_intersection = val_ids.intersection(test_ids)
    if val_test_intersection:
        print("val test overlap！")
        print("overlap ID:", val_test_intersection)
        print("overlap item:")
        for item in validation:
            if item["ID"] in val_test_intersection:
                print(item)
        for item in test:
            if item["ID"] in val_test_intersection:
                print(item)
        raise ValueError

    if not train_val_intersection and not train_test_intersection and not val_test_intersection:
        print("no data overlap")


def hirachy_sample(args,data_list):
    random.seed(args.random_seed)  
    use_hirachy_sample = False
    if use_hirachy_sample:
        grouped_data = defaultdict(list)
        for item in data_list:
            grouped_data[str(int(item["disc_label"]))].append(item)
            
        training = []
        validation = []
        test = []
        for mace_value, items in grouped_data.items():
            random.shuffle(items)
            total = len(items)
            train_size = int(0.6 * total)
            val_size = int(0.2 * total)
            
            training.extend(items[:train_size])
            validation.extend(items[train_size:train_size + val_size])
            test.extend(items[train_size + val_size:])
    else:
        random.shuffle(data_list)
        random.shuffle(data_list)
        random.shuffle(data_list)
        training = []
        validation = []
        test = []
        
        total = len(data_list)
        train_size = int(0.6 * total)
        val_size = int(0.2 * total)
        
        training.extend(data_list[:train_size])
        validation.extend(data_list[train_size:train_size + val_size])
        test.extend(data_list[train_size + val_size:])
        

    check_data_cross(training, validation, test)
    return training,validation,test


def get_loader(args,tokenizer=None):
    with open(args.dataset,'r') as f:
        total_data = json.load(f)
        if "training" in total_data:
            train_list = total_data['training']
            val_list = total_data['validation'] 
            test_list = total_data['test']
        else:
            train_list,val_list,test_list = hirachy_sample(args,total_data)
   
    check_data_cross(train_list, val_list, test_list)
    if args.rank==0:print(f"[!]Random seed {args.random_seed} len(train) {len(train_list)} len(val) {len(val_list)} len(test) {len(test_list)}")

    
    
    args.vary_slices = True
    if args.vary_slices:
        train_transforms = None
        val_transforms = train_transforms

    if args.test_mode:
        test_ds = CustomizedMonaiDataset(data=test_list, transform=None)
        val_sampler =  None
        test_loader = DataLoader(
            test_ds, batch_size=1, shuffle=False, num_workers=args.num_workers, sampler=val_sampler, pin_memory=True,)
        loader = test_loader
    else:
        train_ds = SurvivalDataset(args,data=train_list,tokenizer=tokenizer, transform=train_transforms,training=True)
        val_ds = SurvivalDataset(args,data=val_list, tokenizer=tokenizer,transform=val_transforms,training=False)
        test_ds = SurvivalDataset(args,data=test_list,tokenizer=tokenizer, transform=val_transforms,training=False)
        
        from torch.utils.data import RandomSampler
        # train_sampler = WeightedRandomSampler(weights=train_ds.weights,num_samples=len(train_ds))
        train_sampler = RandomSampler(train_ds)
        # train_sampler = None
        if train_sampler!= None:
            print('using balanced sampling')
        # train_sampler = Sampler(train_ds) if args.distributed else None
        collate_fn = train_ds.custom_collate_fn
        # eval_bs = 1
        eval_bs = args.batch_size
        
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            sampler=train_sampler,
            pin_memory=True,
            drop_last=False,
            collate_fn = collate_fn
            )
        val_loader = DataLoader(
            val_ds, 
            batch_size=eval_bs,
            shuffle=False,
            num_workers=args.num_workers, 
            sampler=None, 
            pin_memory=True, 
            collate_fn = collate_fn
        )
        test_loader = DataLoader(
            test_ds, 
            batch_size=eval_bs,
            shuffle=False,
            num_workers=args.num_workers, 
            sampler=None, 
            pin_memory=True, 
            collate_fn = collate_fn
        )
    loader = [train_loader, val_loader,test_loader]

    return loader
    
