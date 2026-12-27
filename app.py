import os
from pathlib import Path
import torch
from torch import nn
from tokenizers import Tokenizer
import gradio as gr

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device('cpu')
tok = Tokenizer.from_file(str(ROOT / 'artifacts/tokenizer.json'))
ckpt = torch.load(ROOT / 'artifacts/best.pt', map_location=DEVICE, weights=True) if False else torch.load(ROOT / 'artifacts/best.pt', map_location=DEVICE, weights_only=True)
ids = ckpt['ids']
PAD, BOS, EOS = (ids[x] for x in ['[PAD]', '[BOS]', '[EOS]'])

class SharedTransformer(nn.Module):
    def __init__(self,V,M=64,d=128,heads=4,f=256,dropout=0.1):
        super().__init__()
        self.config=dict(V=V,M=M,d=d,heads=heads,f=f,dropout=dropout)
        self.token=nn.Embedding(V,d)
        self.position=nn.Embedding(M,d)
        self.drop=nn.Dropout(dropout)
        self.enc=nn.ModuleList([nn.TransformerEncoderLayer(d,heads,f,dropout,batch_first=True) for _ in range(2)])
        self.dec=nn.ModuleList([nn.TransformerDecoderLayer(d,heads,f,dropout,batch_first=True) for _ in range(2)])
        self.out=nn.Linear(d,V)
    def embed(self,x):
        return self.drop(self.token(x)+self.position(torch.arange(x.size(1),device=x.device)))
    def encode(self,src):
        mask=src.eq(PAD); x=self.embed(src)
        for layer in self.enc: x=layer(x,src_key_padding_mask=mask)
        return x,mask
    def decode(self,tgt,memory,src_mask):
        t=tgt.size(1)
        causal=torch.triu(torch.ones(t,t,device=tgt.device,dtype=torch.bool),diagonal=1)
        x=self.embed(tgt)
        for layer in self.dec:
            x=layer(x,memory,tgt_mask=causal,tgt_key_padding_mask=tgt.eq(PAD),
                    memory_key_padding_mask=src_mask)
        return self.out(x)
    def forward(self,src,tgt):
        mem,mask=self.encode(src)
        return self.decode(tgt,mem,mask)

model = SharedTransformer(**ckpt['config']).to(DEVICE)
model.load_state_dict(ckpt['state'])
model.eval()
M = ckpt['config']['M']

@torch.no_grad()
def translate(text, language):
    if not text or not text.strip():
        return 'Please enter English text.'
    lang = {'German':'DE', 'French':'FR', 'Urdu':'UR'}[language]
    source = [BOS] + tok.encode(text).ids[:M-2] + [EOS]
    memory, mask = model.encode(torch.tensor([source], dtype=torch.long, device=DEVICE))
    prefix = torch.tensor([[ids['['+lang+']']]], dtype=torch.long, device=DEVICE)
    for _ in range(M-1):
        nxt = model.decode(prefix, memory, mask)[:, -1].argmax(-1, keepdim=True)
        prefix = torch.cat([prefix, nxt], dim=1)
        if nxt.item() == EOS:
            break
    return tok.decode(prefix[0, 1:].tolist(), skip_special_tokens=True)

app = gr.Interface(fn=translate,
    inputs=[gr.Textbox(label='English text'), gr.Dropdown(['German','French','Urdu'], value='German', label='Target language')],
    outputs=gr.Textbox(label='Translation'), title='CS4152 Multilingual Translator')
if __name__ == '__main__':
    app.launch(server_name='0.0.0.0', server_port=int(os.environ.get('PORT', 7860)))
