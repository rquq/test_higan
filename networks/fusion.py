import torch, os
from torch import Tensor
import torch.nn as nn
import torchvision.models as models
from networks.transformer import *
from einops import rearrange, repeat
import math
from networks.resnet_dilation import resnet18 as resnet18_dilation
from torch.utils.checkpoint import checkpoint

### merge the handwriting style and printed content
class Mix_TR(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_encoder_layers=3, num_decoder_layers=3,
                 dim_feedforward=1024, dropout=0.1, activation="relu", return_intermediate_dec=False,
                 normalize_before=True, use_checkpoint=True):
        super(Mix_TR, self).__init__()
        self.use_checkpoint = use_checkpoint
        
        
        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        style_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.style_encoder = TransformerEncoder(encoder_layer, num_encoder_layers, style_norm)

        fre_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.fre_encoder = TransformerEncoder(encoder_layer, num_encoder_layers, fre_norm)

        ### fusion the content and style in the transformer decoder
        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        decoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm,
                                        return_intermediate=return_intermediate_dec)
        
        fre_decoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.fre_decoder = TransformerDecoder(decoder_layer, num_decoder_layers, fre_decoder_norm,
                                        return_intermediate=return_intermediate_dec)
        
        self.add_position1D = PositionalEncoding(dropout=0.1, dim=d_model) # add 1D position encoding
        self.add_position2D = PositionalEncoding2D(dropout=0.1, d_model=d_model) # add 2D position encoding
        self.high_pro_mlp = nn.Sequential(
            nn.Linear(d_model, 2048), nn.GELU(), nn.Linear(2048, d_model))
        self.low_pro_mlp = nn.Sequential(
            nn.Linear(d_model, 2048), nn.GELU(), nn.Linear(2048, d_model))
        self.low_feature_filter = nn.Sequential(nn.Linear(d_model, 1), nn.Sigmoid())

        ### projection layers to match d_model
        self.style_proj = nn.Conv2d(512, d_model, kernel_size=1)
        self.freq_proj = nn.Conv2d(512, d_model, kernel_size=1)
        self.content_proj = nn.Linear(512, d_model) # Match ResNet-18 layer4 channels

        self._reset_parameters()

        ### low frequency style encoder
        self.Feat_Encoder = self.initialize_resnet18()
        self.style_dilation_layer = resnet18_dilation().conv5_x
        
        ### hig frequency style encoder
        self.freq_encoder = self.initialize_resnet18()
        self.freq_dilation_layer = resnet18_dilation().conv5_x

        ### content encoder
        self.content_encoder = self.initialize_content_encoder()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def initialize_resnet18(self):
        resnet = models.resnet18()
        # Change first conv to 1 channel as in oneDM
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        path = '/home/quq/machineLearning/oneDM/model_zoo/RN18_class_10400.pth'
        if os.path.exists(path):
            print(f'Loading ResNet weights from {path}')
            ckpt = torch.load(path, map_location='cpu')
            # Adjust first conv if necessary (grayscale adaptation)
            if 'conv1.weight' in ckpt and ckpt['conv1.weight'].shape[1] == 3:
                ckpt['conv1.weight'] = ckpt['conv1.weight'].mean(dim=1, keepdim=True)
            
            # Filter out non-matching keys (like fc layers with different sizes)
            model_dict = resnet.state_dict()
            ckpt = {k: v for k, v in ckpt.items() if k in model_dict and v.size() == model_dict[k].size()}
            resnet.load_state_dict(ckpt, strict=False)
        else:
            print(f'Warning: ResNet checkpoint not found at {path}')

        resnet.layer4 = nn.Identity()
        resnet.fc = nn.Identity()
        resnet.avgpool = nn.Identity()
        return resnet

    def initialize_content_encoder(self):
        resnet = models.resnet18()
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        path = '/home/quq/machineLearning/oneDM/model_zoo/RN18_class_10400.pth'
        if os.path.exists(path):
            ckpt = torch.load(path, map_location='cpu')
            if 'conv1.weight' in ckpt and ckpt['conv1.weight'].shape[1] == 3:
                ckpt['conv1.weight'] = ckpt['conv1.weight'].mean(dim=1, keepdim=True)
            
            # Filter out non-matching keys (like fc layers with different sizes)
            model_dict = resnet.state_dict()
            ckpt = {k: v for k, v in ckpt.items() if k in model_dict and v.size() == model_dict[k].size()}
            resnet.load_state_dict(ckpt, strict=False)
            
        encoder = nn.Sequential(*list(resnet.children())[:-2])
        return encoder

    def process_style_feature(self, encoder, dilation_layer, style, add_position2D, style_encoder, proj_layer):
        style = encoder(style)
        style = rearrange(style, 'n (c h w) ->n c h w', c=256, h=4).contiguous()
        style = dilation_layer(style)
        style = proj_layer(style) # project to d_model (256)
        style = add_position2D(style)
        style = rearrange(style, 'n c h w ->(h w) n c').contiguous()
        if self.use_checkpoint and self.training:
            style = checkpoint(style_encoder, style, use_reentrant=False)
        else:
            style = style_encoder(style)
        return style

    
    def get_low_style_feature(self, style):
        return self.process_style_feature(self.Feat_Encoder, self.style_dilation_layer, style, self.add_position2D, self.style_encoder, self.style_proj)

    def get_high_style_feature(self, laplace):
        return self.process_style_feature(self.freq_encoder, self.freq_dilation_layer, laplace, self.add_position2D, self.fre_encoder, self.freq_proj)

    
    def forward(self, style, laplace, content):
        # get the high frequency and style feature
        anchor_style = style[:, 0].contiguous()
        anchor_high = laplace[:, 0].contiguous()
        anchor_high_feature = self.get_high_style_feature(anchor_high) # t n c

        anchor_high_nce = self.high_pro_mlp(anchor_high_feature) # t n c
        anchor_high_nce = torch.mean(anchor_high_nce, dim=0) # n c

        pos_style = style[:, 1].contiguous()
        pos_high = laplace[:, 1].contiguous()
        pos_high_feature = self.get_high_style_feature(pos_high) # t n c

        pos_high_nce = self.high_pro_mlp(pos_high_feature) # t n c
        pos_high_nce = torch.mean(pos_high_nce, dim=0) # n c
  
        high_nce_emb = torch.stack([anchor_high_nce, pos_high_nce], dim=1) # B 2 C
        high_nce_emb = nn.functional.normalize(high_nce_emb, p=2, dim=2)

        # get the low frequency and style feature
        anchor_low = anchor_style
        anchor_low_feature = self.get_low_style_feature(anchor_low)
        anchor_mask = self.low_feature_filter(anchor_low_feature)
        anchor_low_feature = anchor_low_feature * anchor_mask
        anchor_low_nce = self.low_pro_mlp(anchor_low_feature) # t n c
        anchor_low_nce = torch.mean(anchor_low_nce, dim=0)

        pos_low = pos_style 
        pos_low_feature = self.get_low_style_feature(pos_low)
        pos_mask = self.low_feature_filter(pos_low_feature)
        pos_low_feature = pos_low_feature * pos_mask
        pos_low_nce = self.low_pro_mlp(pos_low_feature)
        pos_low_nce = torch.mean(pos_low_nce, dim=0)

        low_nce_emb = torch.stack([anchor_low_nce, pos_low_nce], dim=1) # B 2 C
        low_nce_emb = nn.functional.normalize(low_nce_emb, p=2, dim=2)

        # content encoder
        # content: [n, t, 1, h, w]
        bs, seq_len, _, h, w = content.shape
        content = rearrange(content, 'n t c h w -> (n t) c h w').contiguous()
        content = self.content_encoder(content)
        content = nn.functional.adaptive_avg_pool2d(content, (1, 1))
        content = rearrange(content, '(n t) c 1 1 -> t n c', n=bs).contiguous() 
        content = self.content_proj(content) # project to d_model
        content = self.add_position1D(content)
        
        if self.use_checkpoint and self.training:
            style_hs = checkpoint(self.decoder, content, anchor_low_feature, None, None, None, None, None, None, use_reentrant=False)
            hs = checkpoint(self.fre_decoder, style_hs[0], anchor_high_feature, None, None, None, None, None, None, use_reentrant=False)
        else:
            style_hs = self.decoder(content, anchor_low_feature, tgt_mask=None)
            hs = self.fre_decoder(style_hs[0], anchor_high_feature, tgt_mask=None)
        
        return hs[0].permute(1, 0, 2).contiguous(), high_nce_emb, low_nce_emb # n t c
    
    def generate(self, style, laplace, content):
        if style.dim() == 4:
            anchor_style = style
            anchor_high = laplace
        elif style.dim() == 5:
            anchor_style = style[:, 0]
            anchor_high = laplace[:, 0]
        else:
            anchor_style = style.contiguous()
            anchor_high = laplace.contiguous()
        
        # get the highg frequency and style feature
        anchor_high_feature = self.get_high_style_feature(anchor_high) # t n c
        # get the low frequency and style feature
        anchor_low = anchor_style
        anchor_low_feature = self.get_low_style_feature(anchor_low)
        anchor_mask = self.low_feature_filter(anchor_low_feature)
        anchor_low_feature = anchor_low_feature * anchor_mask

        # content encoder
        bs, seq_len, _, h, w = content.shape
        content = rearrange(content, 'n t c h w -> (n t) c h w').contiguous()
        content = self.content_encoder(content)
        content = nn.functional.adaptive_avg_pool2d(content, (1, 1))
        content = rearrange(content, '(n t) c 1 1 -> t n c', n=bs).contiguous() 
        content = self.content_proj(content) # project to d_model
        content = self.add_position1D(content)
        # fusion of content and style features
        style_hs = self.decoder(content, anchor_low_feature, tgt_mask=None)
        hs = self.fre_decoder(style_hs[0], anchor_high_feature, tgt_mask=None)
        
        return hs[0].permute(1, 0, 2).contiguous()