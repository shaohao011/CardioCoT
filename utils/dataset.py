import numpy as np
import numpy as np
from collections.abc import Callable, Sequence
from typing import Dict, List, Any, Union, Tuple
from monai.data import Dataset as MonaiDataset
import os
import torch
import pydicom
from torchvision import transforms
import monai
# import albumentations as albu


def get_slices_paths(image_dict, data_item):
    slice_set = 10
    cur_mod_dir = os.path.join(data_item['mod_parent'], "PSIR").replace('../data', 'data')
    if not os.path.exists(cur_mod_dir):
        print(data_item['mod_parent'])
        raise ValueError
    
    slice_files = sorted([os.path.join(cur_mod_dir, i) for i in os.listdir(cur_mod_dir) 
                          if (i not in [".DS_Store", 'mask']) and not (i.endswith('bmp')) and not (i.endswith('png'))])
    slices = []
    slices_paths = []
    norm_trans = monai.transforms.ScaleIntensityRangePercentiles(lower=5, upper=95, b_min=0.0, b_max=1.0, clip=True, channel_wise=False)
    
    for slice_file in slice_files:
        if os.path.isdir(slice_file):
            inner_files = sorted([os.path.join(slice_file, i) for i in os.listdir(slice_file)])
            for inner_file in inner_files:
                ds = pydicom.dcmread(inner_file, force=True)
                window_center = ds[0x0028, 0x1050].value # DS 
                window_width = ds[0x0028, 0x1051].value # DS 
                min_value = window_center - window_width // 2
                max_value = window_center + window_width // 2
                if not hasattr(ds.file_meta, 'TransferSyntaxUID'):
                    ds.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
                pixel_array = ds.pixel_array.astype(float)
                pixel_array = np.clip(pixel_array, min_value, max_value)
                
                slices.append(pixel_array)
                slices_paths.append(inner_file)
        else:
            ds = pydicom.dcmread(slice_file, force=True)
            window_center = ds[0x0028, 0x1050].value # DS 
            window_width = ds[0x0028, 0x1051].value # DS 
            min_value = window_center - window_width // 2
            max_value = window_center + window_width // 2
            if not hasattr(ds.file_meta, 'TransferSyntaxUID'):
                ds.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
            pixel_array = ds.pixel_array.astype(float)
            pixel_array = ds.pixel_array.astype(float)
            pixel_array = np.clip(pixel_array, min_value, max_value)
            slices.append(pixel_array)
            slices_paths.append(slice_file)
    
    if len(slices_paths) == 0:
        print(cur_mod_dir)
        raise ValueError
    slices, slices_paths = sample_slice_files(slices, slices_paths, slice_set)
    slices = [(norm_trans(i)* 255.0).astype(np.uint8) for i in slices]
    
    
    return slices, slices_paths


def sample_slice_files(slice_files, slices_paths,slice_set):
    n = len(slice_files)
    assert len(slices_paths)==n,f"file path not consistent"
    
    if n > slice_set:
        indices = np.linspace(0, n - 1, slice_set, dtype=int)
        sampled_files = [slice_files[i] for i in indices]
        sampled_files_paths = [slices_paths[i] for i in indices]
    else:
        sampled_files = []
        sampled_files_paths = []
        for i in range(slice_set):
            sampled_files.append(slice_files[i % n])
            sampled_files_paths.append(slices_paths[i % n])
            
    return sampled_files,sampled_files_paths


  
    

class SurvivalDataset(MonaiDataset):
    def __init__(self,args, data: Sequence,tokenizer,training:bool, transform: Union[Callable[..., Any], None] = None) -> None:
        # sample data 
        transform = None
        self.data = data
        self.img_size = 256
        self.tokenizer = tokenizer
        self.max_length = 100000
        self.text_inputs_keys = args.text_inputs_keys
        
        
        self.mace1_list = [int(i['disc_label']) for i in self.data if int(i['mace'])==1]
        self.mace0_list = [int(i['disc_label']) for i in self.data if int(i['mace'])==0]
        self.training = False

        norm_trans = monai.transforms.ScaleIntensityRangePercentiles(lower=5, upper=95, b_min=0.0, b_max=1.0, clip=True, channel_wise=False)
        
        if self.training:
            self.data_augmentation_trans = transforms.Compose([
            transforms.Resize((self.img_size,self.img_size)), 
            transforms.RandomHorizontalFlip(p=0.5), 
            transforms.RandomVerticalFlip(p=0.5), 
            transforms.RandomRotation(degrees=15),  
            transforms.RandomResizedCrop(size=self.img_size, scale=(0.8, 1.0)),  
            transforms.ColorJitter(brightness=0.2, contrast=0.2),  
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)), 
            transforms.ToTensor(),  
            norm_trans,
        ])
        else:
            self.data_augmentation_trans = transforms.Compose([
            transforms.Resize((self.img_size,self.img_size)),  
            transforms.ToTensor(), 
            norm_trans,
        ])
        labels0,label_counts0 = np.unique(self.mace0_list,return_counts=True)
        labels1,label_counts1 = np.unique(self.mace1_list,return_counts=True)
        print("[!]Dataset length: ",len(data))
        print('mace1',labels1,label_counts1)
        print('mace0',labels0,label_counts0)
        super().__init__(data, transform)
        
    @property
    def weights(self):
        cls_cnt = {}
        for data_i in self.data:
            label_i = data_i['disc_label']
            if label_i not in cls_cnt: cls_cnt[label_i] = 0
            cls_cnt[label_i] += 1
        cls_cnt = {k: 1 / cls_cnt[k] for k in cls_cnt}
        weights = np.zeros((len(self.data),), dtype=np.float32)
        for idx, data_i in enumerate(self.data):
            label_i = data_i['disc_label']
            weights[idx] = cls_cnt[label_i]
        return weights
    
    def load_and_resize_image(self,image_path):
        size=(self.img_size, self.img_size)
        img = Image.open(image_path)
        # print(img.size)
        # exit()
        if self.training:
            trans = get_training_augmentation()
            img = trans(image=np.array(img))['image']
        else:    
            img = img.resize(size)
        return np.array(img) 
    
    def _transform(self, index: int):
        """
        Fetch single data item from `self.data`.
        """
        
        data_i = self.load_preprocessed_data(self.data[index])
        return data_i

        
    def load_preprocessed_data(self,data_item:dict):
        data_dict = {}
        image_dict  = {}
        use_png = False
        norm_trans = monai.transforms.ScaleIntensityRangePercentiles(lower=5, upper=95, b_min=0.0, b_max=1.0, clip=True, channel_wise=False)
        
        if use_png:
            images_list = data_item['psir_paths']
            resized_images = [self.load_and_resize_image(img_path) for img_path in images_list]
            stacked_images = torch.tensor(np.stack(resized_images)/255.0,dtype=torch.float32)
        else:
            slices,slices_paths = get_slices_paths(image_dict,data_item)
            stacked_images = torch.stack([
                self.data_augmentation_trans(Image.fromarray(i).convert("RGB")) for i in slices
            ])[:,0,::]         
            # print(stacked_images.shape,stacked_images.max(),stacked_images.min())
            
                   
        image_dict['PSIR'] = stacked_images
        data_dict['image_dict'] = image_dict
        
        data_dict['multi_label'] = [int(data_item['Microcirculation_Dysfunction_r']),int(data_item['Intramyocardial_Hemorrhage_r']),int(data_item['Ventricular_Thrombus_r']),int(data_item['Ventricular_Aneurysm_r'])]
        data_dict['y_disc'] = torch.tensor(data_item['disc_label'])
        data_dict['event_time'] = torch.tensor(data_item['survival_months'])
        data_dict['censor'] = torch.tensor(data_item['censorship'])
        
        data_dict['Imaging_Findings'] = data_item['Imaging_Findings']
        data_dict['imaging_diagnosis'] = data_item['Imaging_Diagnosis']
        complication_list = ['Microcirculation Dysfunction:{}','Intramyocardial Hemorrhage:{}','Ventricular Thrombus:{}','Ventricular Aneurysm:{}']
        complication_list = [complication_list[i].format(data_dict['multi_label'][i]) for i in range(len(complication_list))]
        complication_desc = ", ".join(complication_list)
        data_dict['complication'] = complication_desc
        for key in self.text_inputs_keys:
            if key not in data_dict:
                data_dict[key] = data_item[key]
        
        # longCOT
        if "Question" in data_item:
            data_dict['question'] = data_item['Question']
            data_dict['response'] = data_item['Response']
            temp = '## Thinking\n\n{}\n\n## Final Response\n\n{}'
            data_dict['Complex_CoT'] = temp.format(data_item['Complex_CoT'], data_item['Response'])
            
        return data_dict
    
    def custom_collate_fn(self,batch):
        batch_dict = {}

        for key in batch[0].keys():
            if key in self.text_inputs_keys:
                texts = [sample[key] for sample in batch]
                tokenized = self.tokenizer(texts, padding=True, truncation=False, return_tensors="pt",max_length=100000)
                batch_dict[key] = tokenized
            else:
                values = [sample[key] for sample in batch]
                if isinstance(values[0], torch.Tensor):
                    if values[0].dim() == 0:  
                        batch_dict[key] = torch.stack(values)
                    else:  
                        batch_dict[key] = torch.stack(values)
                elif isinstance(values[0], dict):
                    batch_dict[key] = self.custom_collate_fn(values)
                else:
                    batch_dict[key] = values
                        

        return batch_dict
        
        
