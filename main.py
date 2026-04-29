from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

torch.serialization.add_safe_globals([np._core.multiarray.scalar])

class Embeddings(nn.Module):
    def __init__(self, vocab_size, d_model, max_seq_len, dropout=0.1):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop    = nn.Dropout(dropout)

    def forward(self, x):
        B, T = x.shape
        positions = torch.arange(T, device=x.device).unsqueeze(0)
        return self.drop(self.tok_emb(x) + self.pos_emb(positions))


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1, max_seq_len=256):
        super().__init__()
        self.n_heads   = n_heads
        self.head_dim  = d_model // n_heads
        self.qkv       = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj  = nn.Linear(d_model, d_model,     bias=False)
        self.attn_drop = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
        self.register_buffer('mask', mask)

    def forward(self, x):
        B, T, C = x.shape
        Q, K, V = self.qkv(x).split(C, dim=-1)
        def split_heads(t):
            return t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        Q, K, V = split_heads(Q), split_heads(K), split_heads(V)
        scale = self.head_dim ** -0.5
        attn  = (Q @ K.transpose(-2, -1)) * scale
        attn  = attn.masked_fill(self.mask[:T, :T] == 0, float('-inf'))
        attn  = torch.softmax(attn, dim=-1)
        attn  = self.attn_drop(attn)
        out   = attn @ V
        out   = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class FeedForward(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1, max_seq_len=256):
        super().__init__()
        self.ln1  = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout, max_seq_len)
        self.ln2  = nn.LayerNorm(d_model)
        self.ff   = FeedForward(d_model, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, d_model=384, n_heads=6, n_layers=6,
                 max_seq_len=256, dropout=0.0):   # dropout=0 at inference
        super().__init__()
        self.embed    = Embeddings(vocab_size, d_model, max_seq_len, dropout)
        self.blocks   = nn.ModuleList([
            TransformerBlock(d_model, n_heads, dropout, max_seq_len)
            for _ in range(n_layers)
        ])
        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head  = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.tok_emb.weight

    def forward(self, x, targets=None):
        x      = self.embed(x)
        for block in self.blocks:
            x  = block(x)
        x      = self.ln_final(x)
        logits = self.lm_head(x)
        loss   = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        max_ctx = self.embed.pos_emb.num_embeddings
        for _ in range(max_new_tokens):
            idx_cond  = idx[:, -max_ctx:]
            logits, _ = self(idx_cond)
            logits    = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _  = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            probs     = torch.softmax(logits, dim=-1)
            next_tok  = torch.multinomial(probs, num_samples=1)
            idx       = torch.cat([idx, next_tok], dim=1)
        return idx



CHECKPOINT_PATH = os.environ.get('CHECKPOINT_PATH', 'gpt_wikitext2.pt')
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_model():
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Checkpoint not found at '{CHECKPOINT_PATH}'. "
                                f"Set CHECKPOINT_PATH env var or place the file here.")
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    cfg  = ckpt['cfg']
    model = GPT(
        vocab_size  = ckpt['vocab_size'],
        d_model     = cfg['d_model'],
        n_heads     = cfg['n_heads'],
        n_layers    = cfg['n_layers'],
        max_seq_len = cfg['max_seq_len'],
        dropout     = 0.0,   # always 0 at inference
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    stoi = ckpt['stoi']
    itos = ckpt['itos']
    return model, stoi, itos, cfg

model, stoi, itos, cfg = load_model()
print(f"Model loaded from '{CHECKPOINT_PATH}' on {device}")

def encode(s):
    return [stoi.get(c, 0) for c in s]

def decode(ids):
    return ''.join([itos.get(i, '') for i in ids])



app = FastAPI(
    title="GPT WikiText-2 API",
    description="Text generation API backed by a GPT trained from scratch on WikiText-2.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    # tighten this in production (e.g. your frontend domain)
    allow_methods=["*"],
    allow_headers=["*"],
)



class GenerateRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=500,
        example="The history of the Roman Empire"
    )
    max_new_tokens: int = Field(default=200, ge=1,  le=1000)
    temperature:    float = Field(default=0.8, ge=0.1, le=2.0)
    top_k:          int | None = Field(default=50,  ge=1,  le=500)

class GenerateResponse(BaseModel):
    prompt:    str
    generated: str          # only the newly generated part
    full_text: str          # prompt + generated
    tokens_generated: int


class HealthResponse(BaseModel):
    status:     str
    device:     str
    vocab_size: int
    d_model:    int
    n_layers:   int
    max_seq_len: int



@app.get("/health", response_model=HealthResponse, tags=["Meta"])
def health():
    """Check that the model is loaded and ready."""
    return HealthResponse(
        status      = "ok",
        device      = device,
        vocab_size  = cfg['vocab_size'] if 'vocab_size' in cfg else len(stoi),
        d_model     = cfg['d_model'],
        n_layers    = cfg['n_layers'],
        max_seq_len = cfg['max_seq_len'],
    )


@app.post("/generate", response_model=GenerateResponse, tags=["Generation"])
def generate(req: GenerateRequest):
    """
    Generate text continuing from the given prompt.

    - **prompt**: seed text for the model
    - **max_new_tokens**: how many characters to generate (1–1000)
    - **temperature**: lower = more focused, higher = more creative (0.1–2.0)
    - **top_k**: restrict sampling to top-k tokens. Pass null to disable.
    """
    prompt_ids = encode(req.prompt)
    if len(prompt_ids) == 0:
        raise HTTPException(status_code=400, detail="Prompt encodes to zero tokens.")

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    try:
        with torch.no_grad():
            out = model.generate(
                idx,
                max_new_tokens = req.max_new_tokens,
                temperature    = req.temperature,
                top_k          = req.top_k,
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

    all_ids       = out[0].tolist()
    full_text     = decode(all_ids)
    generated     = decode(all_ids[len(prompt_ids):])

    return GenerateResponse(
        prompt           = req.prompt,
        generated        = generated,
        full_text        = full_text,
        tokens_generated = len(all_ids) - len(prompt_ids),
    )


@app.get("/", tags=["Meta"])
def root():
    return {"message": "GPT API is running. POST to /generate or visit /docs."}