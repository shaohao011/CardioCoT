from torch import nn
from torchvision.models import resnet18
import torch.nn as nn
import torch
from torchvision.models import vgg16
from torchvision.models import vit_b_16
from timm import create_model
from monai.networks.nets import DenseNet121
import torch.nn.functional as F
from collections import OrderedDict
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel,AutoTokenizer
from torchvision.models import efficientnet_b0
import torch
import torch.nn as nn
from .attention_pooling import GatedAttention

class SinPositionEncoding(nn.Module):
    def __init__(self, max_sequence_length, d_model, base=10000):
        super().__init__()
        self.max_sequence_length = max_sequence_length
        self.d_model = d_model
        self.base = base

    def forward(self):
        pe = torch.zeros(self.max_sequence_length, self.d_model, dtype=torch.float) 
        exp_1 = torch.arange(self.d_model // 2, dtype=torch.float)  
        exp_value = exp_1 / (self.d_model / 2)

        alpha = 1 / (self.base ** exp_value)  
        out = torch.arange(self.max_sequence_length, dtype=torch.float)[:, None] @ alpha[None, :]  
        embedding_sin = torch.sin(out)
        embedding_cos = torch.cos(out)

        pe[:, 0::2] = embedding_sin  
        pe[:, 1::2] = embedding_cos  
        return pe

class CrossAttention_Qformer(nn.Module):
    def __init__(self, dim_img, dim_text, dim_set, num_heads=8, d_model=768, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.dim_head = d_model // num_heads
        
        self.to_q = nn.Linear(dim_img, d_model)
        self.to_k = nn.Linear(dim_text, d_model)
        self.to_v = nn.Linear(dim_text, d_model)
        
        self.proj = nn.Linear(d_model, dim_set)
        self.dropout = nn.Dropout(dropout)

    def forward(self, image_feats, text_feats):
        B, img_len, _ = image_feats.shape
        txt_len = text_feats.shape[1]
        
        Q = self.to_q(image_feats)  
        K = self.to_k(text_feats)   
        V = self.to_v(text_feats)   
        
        Q = Q.view(B, img_len, self.num_heads, self.dim_head).permute(0, 2, 1, 3)  
        K = K.view(B, txt_len, self.num_heads, self.dim_head).permute(0, 2, 1, 3)  
        V = V.view(B, txt_len, self.num_heads, self.dim_head).permute(0, 2, 1, 3)  
        
        scale = 1.0 / (self.dim_head ** 0.5)
        attn = (Q @ K.transpose(-2, -1)) * scale  
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        out = attn @ V  
        out = out.transpose(1, 2).contiguous().view(B, img_len, self.d_model)  
        
        out = self.proj(out) 
        return out
    
class CrossAttention_best(nn.Module):
    def __init__(self, image_dim, text_dim, attention_dim):
        super(CrossAttention_best, self).__init__()
        self.image_dim = image_dim
        self.text_dim = text_dim
        self.attention_dim = attention_dim

        self.image_projection = nn.Linear(image_dim, attention_dim)
        
        self.text_projection = nn.Linear(text_dim, attention_dim)

        self.q_linear = nn.Linear(attention_dim, attention_dim)
        self.k_linear = nn.Linear(attention_dim, attention_dim)
        self.v_linear = nn.Linear(attention_dim, attention_dim)

        self.output_linear = nn.Linear(attention_dim, text_dim)

    def forward(self, image_features, text_features):
        image_proj = self.image_projection(image_features)  
        text_proj = self.text_projection(text_features)    
        
        Q = self.q_linear(image_proj)  
        K = self.k_linear(text_proj)  
        V = self.v_linear(text_proj)  
        
        attention_scores = torch.matmul(Q, K.transpose(1, 0)) / (self.attention_dim ** 0.5)  # [B, B]
        attention_probs = F.softmax(attention_scores, dim=-1)  #
        
        context = torch.matmul(attention_probs, V)  #

        output = self.output_linear(context)  # 

        return output

class CrossAttention(nn.Module):
    def __init__(self,image_dim,text_dim, embed_dim, num_heads=8):
        super(CrossAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        self.img_porj = nn.Linear(image_dim,embed_dim)
        self.text_porj = nn.Linear(text_dim,embed_dim)

        self.query_proj = nn.Linear(embed_dim, embed_dim)
        self.key_proj = nn.Linear(embed_dim, embed_dim)
        self.value_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, image_dim)

    def forward(self, query, key):
        query = self.img_porj(query)
        key = self.text_porj(key)
        value = key
        
        batch_size = query.size(0)

        # Project inputs to multi-head space
        query = self.query_proj(query)  # [8, 49, 1280]
        key = self.key_proj(key)        # [8, 8, 1280]
        value = self.value_proj(value)  # [8, 8, 1280]

        # Reshape to [batch_size, num_heads, seq_len, head_dim]
        query = query.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)  # [8, num_heads, 49, head_dim]
        key = key.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)      # [8, num_heads, 8, head_dim]
        value = value.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)  # [8, num_heads, 8, head_dim]

        # Compute attention scores
        scores = torch.matmul(query, key.transpose(-2, -1)) / (self.head_dim ** 0.5)  # [8, num_heads, 49, 8]
        attention_weights = F.softmax(scores, dim=-1)

        # Apply attention to values
        output = torch.matmul(attention_weights, value)  # [8, num_heads, 49, head_dim]

        # Reshape back to [batch_size, seq_len, embed_dim]
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.embed_dim)  # [8, 49, 1280]

        # Final linear layer
        output = self.out_proj(output)

        return output


class SelfAttention(nn.Module):
    def __init__(self, embed_size: int, heads: int):
        super(SelfAttention, self).__init__()
        self.embed_size = embed_size
        self.heads = heads
        self.head_dim = embed_size // heads
        
        assert self.head_dim * heads == embed_size, "Embedding size must be divisible by number of heads"

        self.query = nn.Linear(embed_size, embed_size)
        self.key = nn.Linear(embed_size, embed_size)
        self.value = nn.Linear(embed_size, embed_size)

        self.fc_out = nn.Linear(embed_size, embed_size)

    def forward(self, values: torch.Tensor, keys: torch.Tensor, query: torch.Tensor, mask: torch.Tensor = None):
        N = query.shape[0]
        value_len, key_len, query_len = values.shape[1], keys.shape[1], query.shape[1]

        queries = self.query(query)
        keys = self.key(keys)
        values = self.value(values)

        queries = queries.view(N, query_len, self.heads, self.head_dim).transpose(1, 2)
        keys = keys.view(N, key_len, self.heads, self.head_dim).transpose(1, 2)
        values = values.view(N, value_len, self.heads, self.head_dim).transpose(1, 2)

        energy = torch.matmul(queries, keys.transpose(-1, -2))  # (N, heads, query_len, key_len)

        if mask is not None:
            energy = energy.masked_fill(mask == 0, float('-1e20'))

        attention = torch.softmax(energy / (self.embed_size ** (1 / 2)), dim=-1)

        out = torch.matmul(attention, values)  # (N, heads, query_len, head_dim)

        out = out.transpose(1, 2).contiguous().view(N, query_len, self.heads * self.head_dim)

        out = self.fc_out(out)

        return out

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=512):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)  
        self.fc2 = nn.Linear(hidden_dim, input_dim)          
        self.relu = nn.ReLU()                       

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x
    
    
def get_model(img_size=224,in_channels=5,out_channels=2,model_index=0):
    if model_index==-1:
        model = DenseNet121(spatial_dims=2,  in_channels=in_channels,out_channels=out_channels,pretrained=False)
    elif model_index==0:
        class my_densenet121(nn.Module):
            def __init__(self,in_channels,out_channels) -> None:
                super().__init__()
                self.model = DenseNet121(spatial_dims=2,  in_channels=in_channels,out_channels=out_channels,pretrained=False)
                self.class_layers = nn.Sequential(
                    OrderedDict(
                        [
                            ("relu", nn.ReLU()),
                            ("pool", nn.AdaptiveAvgPool2d(1)),
                            ("flatten", nn.Flatten(1)),
                            
                                    ]
                                )
                            )
                self.cls_head = nn.Linear(1024, out_channels)
                self.cls_head_2 = nn.Linear(1024, 4)
                self.projector = nn.Linear(1024,512)
                self.fusion_module = nn.Sequential(
                    MLP(input_dim=1024,hidden_dim=512),
                    MLP(input_dim=1024,hidden_dim=512),
                    MLP(input_dim=1024,hidden_dim=512),
                    MLP(input_dim=1024,hidden_dim=512),
                    MLP(input_dim=1024,hidden_dim=512),
                    MLP(input_dim=1024,hidden_dim=512),
                    # MLP(input_dim=1024,hidden_dim=256),
                    # MLP(input_dim=1024,hidden_dim=256),
                    )
            def forward(self, x: torch.Tensor,aux=None) -> torch.Tensor:
                x = self.model.features(x)
                x = self.class_layers(x)
                if aux!=None:
                    x = self.projector(x)
                    x = torch.cat([x,aux],dim=1)
                    x = self.fusion_module(x)
                x1 = self.cls_head(x)
                x2 = self.cls_head_2(x)
                return [x1,x2]
        model = my_densenet121(in_channels=in_channels,out_channels=out_channels)
        # pre_ckpt = torch.load('checkpoints/densenet121-a639ec97.pth',map_location='cpu')
        # del pre_ckpt['features.conv0.weight']
        # model.load_state_dict(pre_ckpt,strict=False)
    elif model_index==1:
        model = resnet18(pretrained=False)
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)  
        model.fc = nn.Linear(model.fc.in_features, 2)  
    elif model_index==2:
        model = vgg16(pretrained=False)
        model.features[0] = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1)  
        model.classifier[6] = nn.Linear(4096, 2)  
    elif model_index==3:
        model = vit_b_16(pretrained=False)
        model.conv_proj = nn.Conv2d(in_channels, model.conv_proj.out_channels, kernel_size=16, stride=16)  

    elif model_index==4:
        model = create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=2)
        model.patch_embed.proj = nn.Conv2d(in_channels, model.patch_embed.proj.out_channels, kernel_size=4, stride=4, padding=0)  
    elif model_index==5:
        from models.unet3D import make_model
        
        model = make_model(in_channels,2, (336, 336, 6),16, '')
    elif model_index==6:
        pretrain_model = "openai/clip-vit-large-patch14-336"
        from .vit import CLIPWithVariableD
        model = CLIPWithVariableD(pretrained_model=pretrain_model,num_classes=2)
    elif model_index == 7:
        from .vit_vary_size import CustomCLIPVisionEncoder
        model = CustomCLIPVisionEncoder(img_size=img_size,patch_size=16,hidden_size=480,num_classes=out_channels)
    elif model_index == 8:
        from .DenseNet import DenseNetWithDAFT
        model = DenseNetWithDAFT(spatial_dims=2,in_channels=in_channels,out_channels=out_channels,fusion_feature=True) 
        pre_ckpt = torch.load('checkpoints/densenet121-a639ec97.pth',map_location='cpu')
        del pre_ckpt['features.conv0.weight']
        model.load_state_dict(pre_ckpt,strict=False)
    elif model_index == 9:
        from .sam_attn import MedSAM2D_AttnPool,MedSAM2DShare_AttnPool
        # model = MedSAM2D_AttnPool(out_channels=2)
        model = MedSAM2DShare_AttnPool(out_channels=2)
    elif model_index == 10:
        from .uniformer import make_model
        model = make_model(1,out_channels) 
    elif model_index == 11:
        cls_head = nn.Linear(in_features=512,out_features=out_channels)
        model = nn.Sequential(
                nn.BatchNorm1d(512),
                MLP(input_dim=512,hidden_dim=512),
                nn.BatchNorm1d(512),
                MLP(input_dim=512,hidden_dim=512),
                MLP(input_dim=512,hidden_dim=512),
                MLP(input_dim=512,hidden_dim=512),
                MLP(input_dim=512,hidden_dim=512),
                MLP(input_dim=512,hidden_dim=512),
                MLP(input_dim=512,hidden_dim=512),
                MLP(input_dim=512,hidden_dim=512),
                nn.BatchNorm1d(512),
                MLP(input_dim=512,hidden_dim=512),
                MLP(input_dim=512,hidden_dim=512),
                MLP(input_dim=512,hidden_dim=512),
                nn.BatchNorm1d(512),
                MLP(input_dim=512,hidden_dim=256),
                MLP(input_dim=512,hidden_dim=128),
                MLP(input_dim=512,hidden_dim=128),
                MLP(input_dim=512,hidden_dim=128),
                MLP(input_dim=512,hidden_dim=128),
                MLP(input_dim=512,hidden_dim=128),
                nn.BatchNorm1d(512),
                cls_head
        )
        return model
        
        
    return model


class MacePredictMMF(nn.Module):
    def __init__(self,args,in_channels=5,out_channels=2,model_index=-1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.model_index = model_index
        self.llm_name = args.llm_name
        self.attention_dim = 1024
        self.use_text_inputs = args.use_text_inputs
        self.pure_text_inputs = args.pure_text_inputs
        self.device = args.device
        if model_index==-1:
            self.vision_model = DenseNet121(spatial_dims=2,  in_channels=in_channels,out_channels=out_channels,pretrained=False)
            pre_ckpt = torch.load('models/checkpoints/densenet121-a639ec97.pth',map_location='cpu')
            del pre_ckpt['features.conv0.weight']
            self.vision_model.load_state_dict(pre_ckpt,strict=False)
            self.class_layers = nn.Sequential(
                    OrderedDict(
                        [
                            ("relu", nn.ReLU()),
                            ("pool", nn.AdaptiveAvgPool2d(1)),
                            # ("pool", nn.AdaptiveAvgPool1d(1)),
                            ("flatten", nn.Flatten(1)),
                                    ]
                                )
                            )
            self.img_dim = 1024
        elif model_index==0:
            self.vision_model = efficientnet_b0(pretrained=False)
            self.vision_model.features[0][0] = nn.Conv2d(in_channels=in_channels,out_channels=32,kernel_size=(3,3),stride=(2,2),padding=(1,1),bias=False)
            self.class_layers = nn.Sequential(
                    OrderedDict(
                        [
                            ("pool", nn.AdaptiveAvgPool2d(1)),
                            ("flatten", nn.Flatten(1)),
                                    ]
                                )
                            )
            self.img_dim = 1280
        if args.llm_name == "clinicalBERT":
            self.text_model  = AutoModel.from_pretrained("medicalai/ClinicalBERT")
            self.llm_tokenizer = AutoTokenizer.from_pretrained("medicalai/ClinicalBERT")
            self.text_dim=768
        elif args.llm_name == "T5-3B":
            t5_name="t5-base"
            self.llm_tokenizer = T5Tokenizer.from_pretrained(f"llms/google-t5/{t5_name}")
            self.text_model  = T5ForConditionalGeneration.from_pretrained(f"llms/google-t5/{t5_name}")
            if t5_name=="t5-base":
                self.text_dim = 768
            elif t5_name == "t5-3b":
                self.text_dim = 1024
            else:
                raise ValueError
        self.use_qformer = False
        if self.use_qformer:
            self.cross_attention  = CrossAttention_Qformer(dim_img=1024, dim_text=self.text_dim, dim_set=1024, num_heads=8, d_model=1024)
        else:
            self.cross_attention = CrossAttention_best(image_dim=self.text_dim, text_dim=self.text_dim, attention_dim=self.attention_dim)
        self.cls_head = nn.Linear(self.text_dim,self.out_channels)
        self.proj = nn.Linear(self.img_dim,self.text_dim)
        self.gated_attention = GatedAttention(in_dim=self.text_dim,embed_dim=512)
        self.pos_embed = SinPositionEncoding(max_sequence_length=len(args.text_inputs_keys)+1,d_model=self.text_dim, base=10000).forward().to(args.device)
    
    def forward(self,x,text_input=None,keys=[]):
        
        if self.pure_text_inputs:
            x = torch.ones((text_input[keys[0]]['input_ids'].shape[0],1024,8,8)).to(self.device)
        else:
            x = self.vision_model.features(x)
        if self.pure_text_inputs:
            x = torch.ones_like(x)
        if text_input!=None:
            if self.use_qformer:
                text_features = self.text_model.encoder(**text_input).last_hidden_state
                B,_,h,w = x.shape
                x = x.contiguous().view(B, 64, 1024)  
                x = self.cross_attention(x,text_features)
                x = self.class_layers(x.permute(0,2,1).view(B,1024,8,8))
            else:
                if self.model_index==0:
                    B,_,h,w = x.shape
                    x = x.contiguous().view(B, 1280, 64)  
                    text_features = self.text_model.encoder(**text_input).last_hidden_state
                    x = self.cross_attention(x.permute(0,2,1),text_features)
                    x = x.contiguous().view(B, 1280, 8,8)
                    x = self.class_layers(x)
                else:
                    x = self.class_layers(x) # [B,1024]
                    text_features_list = []
                    for llm_key in keys:
                        text_features_list.append(self.text_model.encoder(**text_input[llm_key]).last_hidden_state[:,0:1,:])
                    x = self.proj(x)
                    text_features_list.insert(0,x.unsqueeze(1))
                    pos = self.pos_embed.unsqueeze(0).repeat(x.shape[0],1,1)
                    out,score = self.gated_attention(pos+torch.cat(text_features_list,dim=1)) # B 1 1024
                    x = out.squeeze(1)
                    x = self.cross_attention(out.squeeze(1),out.squeeze(1))
        else:
            x = self.class_layers(x)
            x = self.proj(x)
            x = self.cross_attention(x,x)
            score = None
        x = self.cls_head(x)
        return x,score

if __name__=="__main__":
    data = torch.randn((3,6,336,336))
    B = 32
    image_features = torch.randn(B, 1024)
    text_features = torch.randn(B, 512)

    cross_attention = CrossAttention(image_dim=1024, text_dim=512, attention_dim=256)

    fused_features = cross_attention(image_features, text_features)

    print(fused_features.shape) 
    
        
