import math, os, time, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import GPT2TokenizerFast, get_cosine_schedule_with_warmup
from vanilla_transformer import VanillaTransformer

class PackedLmDataset(Dataset):
    """
    Takes a long token stream and returns blocks of length block_size+1:
    input: x[0:bs] -> predict x[1:bs+1]
    """
    def __init__(self, ids: torch.Tensor, block_size: int):
        self.ids = ids
        self.block = block_size
        self.n = (len(ids) - 1) // block_size

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        s = i * self.block
        x = self.ids[s : s + self.block + 1]
        return {
            "input_ids": x[:-1],                          # [bs]
            "labels":    x[1:],                           # [bs]
            "attention_mask": torch.ones(self.block, dtype=torch.long),
        }

def load_wiki40b_tokenized(block_size: int, tokenizer_name: str = "gpt2", max_samples: int = None):
    """Load and tokenize Wiki-40B dataset"""
    tok = GPT2TokenizerFast.from_pretrained(tokenizer_name)
    # ensure special tokens exist
    if tok.eos_token is None:
        tok.add_special_tokens({"eos_token": ""})
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print("Loading Wiki-40B dataset...")
    ds = load_dataset("google/wiki40b", "en", streaming=True)
    
    print("Tokenizing training data...")
    train_tok = []
    sample_count = 0
    
    for batch in ds["train"]:
        if max_samples and sample_count >= max_samples:
            break
        
        # Clean the text - remove special markers
        text = batch["text"]
        # Remove special markers like _START_ARTICLE_, _START_SECTION_, etc.
        text = text.replace("_START_ARTICLE_", "").replace("_START_SECTION_", "").replace("_START_PARAGRAPH_", "").replace("_NEWLINE_", " ")
        text = text.strip()
        
        if len(text) < 50:  # Skip very short texts
            continue
            
        # Use encode() instead of __call__() to get token IDs directly
        tokens = tok.encode(text, add_special_tokens=False, truncation=True, max_length=block_size)
        if len(tokens) > 20:  # Only keep sequences with reasonable length
            train_tok.append(tokens)
            sample_count += 1
            if sample_count % 1000 == 0:
                print(f"Processed {sample_count} samples...")
        else:
            if sample_count < 5:  # Only print first few for debugging
                print(f"Skipping short text: {len(tokens)} tokens, text preview: {text[:100]}...")
    
    print("Tokenizing validation data...")
    val_tok = []
    sample_count = 0
    
    for batch in ds["validation"]:
        if max_samples and sample_count >= max_samples // 10:  # Smaller validation set
            break
        
        # Clean the text - remove special markers
        text = batch["text"]
        text = text.replace("_START_ARTICLE_", "").replace("_START_SECTION_", "").replace("_START_PARAGRAPH_", "").replace("_NEWLINE_", " ")
        text = text.strip()
        
        if len(text) < 50:  # Skip very short texts
            continue
            
        # Use encode() instead of __call__() to get token IDs directly
        tokens = tok.encode(text, add_special_tokens=False, truncation=True, max_length=block_size)
        if len(tokens) > 20:
            val_tok.append(tokens)
            sample_count += 1
            if sample_count % 100 == 0:
                print(f"Processed {sample_count} validation samples...")

    def _flatten(list_of_lists):
        flat = []
        for seq in list_of_lists:
            if len(seq):
                flat.extend(seq)
            flat.append(tok.eos_token_id)  # separate docs
        return torch.tensor(flat, dtype=torch.long)

    train_stream = _flatten(train_tok)
    val_stream   = _flatten(val_tok)

    train_ds = PackedLmDataset(train_stream, block_size)
    val_ds   = PackedLmDataset(val_stream, block_size)
    
    print(f"Created {len(train_ds)} training samples and {len(val_ds)} validation samples")
    return train_ds, val_ds, tok

# ------------------------------
# Training utilities
# ------------------------------
@torch.no_grad()
def evaluate_ppl(model, dl, pad_id, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in dl:
        x = batch["input_ids"].to(device)
        y = batch["labels"].to(device)
        logits, _ = model(x, y, pad_id=pad_id)
        # Calculate loss with sum reduction for proper perplexity
        loss = F.cross_entropy(
            logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
            y[:, 1:].contiguous().view(-1),
            ignore_index=pad_id,
            reduction='sum'
        )
        # Count non-padding tokens for normalization
        n = (y[:, 1:] != pad_id).sum().item()
        total_loss += loss.item()
        total_tokens += n
    model.train()
    if total_tokens == 0:
        return float("inf")
    avg_nll = total_loss / total_tokens
    return math.exp(avg_nll)  # perplexity

def save_checkpoint(model, optimizer, scheduler, step, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step
    }, os.path.join(out_dir, f"ckpt_step{step}.pt"))

# ------------------------------
# Main
# ------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block_size", type=int, default=512)
    ap.add_argument("--n_layers", type=int,  default=12)
    ap.add_argument("--n_heads", type=int,   default=12)
    ap.add_argument("--embed_dim", type=int, default=768)
    ap.add_argument("--ff_mult", type=int,   default=4)
    ap.add_argument("--dropout", type=float, default=0.1)

    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--steps", type=int,      default=50000000)  # More steps for larger dataset
    ap.add_argument("--lr", type=float,       default=5e-4)
    ap.add_argument("--warmup_steps", type=int, default=2000)  # More warmup
    ap.add_argument("--log_every", type=int,  default=100)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--out_dir", type=str,    default="checkpoints_vanilla_wiki40b")
    ap.add_argument("--tokenizer", type=str,  default="gpt2")
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int,       default=1337)
    ap.add_argument("--no_amp", action="store_true", help="disable autocast AMP")
    ap.add_argument("--max_samples", type=int, default=None, help="max samples to process from dataset (None = use all)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Data
    train_ds, val_ds, tok = load_wiki40b_tokenized(args.block_size, args.tokenizer, args.max_samples)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, drop_last=False, pin_memory=True)

    # Model
    model = VanillaTransformer(
        vocab_size=len(tok), embed_dim=args.embed_dim,
        n_layers=args.n_layers, n_heads=args.n_heads,
        dropout=args.dropout, ff_mult=args.ff_mult,
        block_size=args.block_size, tie_weights=True
    ).to(device)

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    print(f"Model size: {total_params * 4 / 1024 / 1024:.1f} MB")

    # Optim & sched
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=args.steps
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(not args.no_amp and device=="cuda"))
    pad_id = tok.pad_token_id

    model.train()
    t0 = time.time()
    it = iter(train_dl)

    for step in range(1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_dl)
            batch = next(it)

        x = batch["input_ids"].to(device, non_blocking=True)
        y = batch["labels"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=(not args.no_amp and device=="cuda")):
            logits, loss = model(x, y, pad_id=pad_id)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if step % args.log_every == 0:
            dt = time.time() - t0
            print(f"step {step:6d} | loss {loss.item():.4f} | {dt:.1f}s since last log")
            t0 = time.time()

        if step % args.eval_every == 0:
            ppl = evaluate_ppl(model, val_dl, pad_id, device)
            print(f"[eval] step {step:6d} | valid ppl {ppl:.2f}")

        # Save checkpoint every 20,000 steps
        if step % 20000 == 0:
            save_checkpoint(model, optimizer, scheduler, step, args.out_dir)

    # final save
    save_checkpoint(model, optimizer, scheduler, args.steps, args.out_dir)
    print("Training complete.")

if __name__ == "__main__":
    main() 