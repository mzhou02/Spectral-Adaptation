import math, argparse, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import GPT2TokenizerFast

from vanilla_transformer import VanillaTransformer
from svd_ft import replace_with_svf, collect_svf_params, freeze_all_params, svf_l2_regularizer

# ---------- Formatting ----------
# We turn each dialog into a single sequence of role-tagged utterances.
# Example:
# <s> [USER] Hi! [/USR] [SYS] Hello, how can I help? [/SYS] ... </s>
ROLE_USER = "[USER]"
ROLE_SYS  = "[SYS]"
END_USR   = "[/USR]"
END_SYS   = "[/SYS]"

def format_dialog(turns):
    parts = []
    speaker_is_user = True
    for utt in turns:
        if speaker_is_user:
            parts.append(f"{ROLE_USER} {utt.strip()} {END_USR}")
        else:
            parts.append(f"{ROLE_SYS} {utt.strip()} {END_SYS}")
        speaker_is_user = not speaker_is_user
    return " ".join(parts)

# ---------- Dataset ----------
class DailyDialogSFT(Dataset):
    def __init__(self, split, tokenizer: GPT2TokenizerFast, block_size: int):
        self.tok = tokenizer
        self.block = block_size
        
        # Use OASST1 dataset for high-quality conversational training
        raw = load_dataset("OpenAssistant/oasst1", split=split)
        print(f"Loaded OASST1 dataset: {len(raw)} examples")
        
        # Group messages into conversations
        conversations = self._group_oasst1_conversations(raw)
        
        # Ensure special tokens exist, and add role tokens
        added = self.tok.add_tokens([ROLE_USER, ROLE_SYS, END_USR, END_SYS], special_tokens=False)
        self.eos = self.tok.eos_token

        self.samples = []
        for dialogue in conversations:
            text = format_dialog(dialogue) + " " + self.eos
            ids = self.tok.encode(text, add_special_tokens=False)
            
            # Pack into chunks of length block_size+1 with simple sliding; or just truncate for simplicity
            if len(ids) <= 2: 
                continue
            # Truncate to block size for simplicity (you can also implement packer)
            ids = ids[:self.block + 1]
            self.samples.append(torch.tensor(ids, dtype=torch.long))
        
        print(f"Created {len(self.samples)} training samples")

    def _group_oasst1_conversations(self, raw_data):
        """Group OASST1 messages into conversation threads"""
        conversations = []
        
        # Create a mapping of message_id to message
        messages = {}
        for msg in raw_data:
            messages[msg['message_id']] = msg
        
        # Find root messages (those without parents or with parent_id that doesn't exist)
        root_messages = []
        for msg in raw_data:
            if msg['parent_id'] is None or msg['parent_id'] not in messages:
                root_messages.append(msg)
        
        # Build conversation threads from root messages
        for root in root_messages:
            conversation = self._build_conversation_thread(root, messages)
            if len(conversation) >= 2:  # Only keep conversations with at least 2 turns
                conversations.append(conversation)
        
        return conversations
    
    def _build_conversation_thread(self, root_msg, messages):
        """Recursively build a conversation thread from a root message"""
        conversation = []
        current_msg = root_msg
        
        while current_msg is not None:
            # Add the message text to the conversation
            if current_msg['role'] == 'prompter':
                conversation.append(current_msg['text'])
            elif current_msg['role'] == 'assistant':
                conversation.append(current_msg['text'])
            
            # Find the next message in the thread
            next_msg = None
            for msg in messages.values():
                if msg['parent_id'] == current_msg['message_id']:
                    next_msg = msg
                    break
            
            current_msg = next_msg
        
        return conversation

    def __len__(self): 
        return len(self.samples)

    def __getitem__(self, i):
        ids = self.samples[i]
        # Ensure all sequences have the same length (block_size)
        if len(ids) < self.block:
            # Pad with EOS token
            padding = torch.full((self.block - len(ids),), self.tok.eos_token_id, dtype=torch.long)
            ids = torch.cat([ids, padding])
        else:
            # Truncate to block_size
            ids = ids[:self.block]
        
        # shift by 1: predict t+1 from t
        x = ids[:-1]
        y = ids[1:].clone()
        attn = torch.ones_like(x)
        # For SFT we *could* mask prompt, but here we want full language modeling on dialog style,
        # so no masking (no -100) except padding if any (we have none).
        return {"input_ids": x, "labels": y, "attention_mask": attn}

# ---------- Eval: perplexity ----------
@torch.no_grad()
def evaluate_ppl(model, dl, pad_id, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for batch in dl:
        x = batch["input_ids"].to(device)
        y = batch["labels"].to(device)
        logits, _ = model(x, y, pad_id=pad_id)
        loss = F.cross_entropy(
            logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
            y[:, 1:].contiguous().view(-1),
            ignore_index=pad_id,
            reduction="sum"
        )
        total_loss += loss.item()
        total_tokens += y[:, 1:].numel()
    model.train()
    if total_tokens == 0: 
        return float("inf")
    return math.exp(total_loss / total_tokens)

# ---------- Main fine-tune ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block_size", type=int, default=512)
    ap.add_argument("--n_layers", type=int, default=12)
    ap.add_argument("--n_heads", type=int, default=12)
    ap.add_argument("--embed_dim", type=int, default=768)
    ap.add_argument("--ff_mult",  type=int, default=4)
    ap.add_argument("--dropout",  type=float, default=0.1)

    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--steps",      type=int, default=6000)
    ap.add_argument("--lr",         type=float, default=5e-4)    # SVF can use higher LR
    ap.add_argument("--reg_lambda", type=float, default=1e-4)
    ap.add_argument("--log_every",  type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=600)
    ap.add_argument("--tokenizer",  type=str, default="gpt2")
    ap.add_argument("--base_ckpt",  type=str, default=None)      # optional: path to your WT103 base ckpt
    ap.add_argument("--svf_rank",   type=int, default=None)      # e.g., 1024 to truncate SVD
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = GPT2TokenizerFast.from_pretrained(args.tokenizer)
    if tok.eos_token is None:
        tok.add_special_tokens({"eos_token": ""})
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_ds = DailyDialogSFT("train", tok, args.block_size)
    valid_ds = DailyDialogSFT("validation", tok, args.block_size)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    valid_dl = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    model = VanillaTransformer(
        vocab_size=len(tok), embed_dim=args.embed_dim,
        n_layers=args.n_layers, n_heads=args.n_heads,
        dropout=args.dropout, ff_mult=args.ff_mult,
        block_size=args.block_size, tie_weights=True
    ).to(device)

    if args.base_ckpt:
        state = torch.load(args.base_ckpt, map_location="cpu")
        # Handle vocabulary size mismatch by loading what we can
        model_state = model.state_dict()
        for key in state["model"]:
            if key in model_state:
                if state["model"][key].shape == model_state[key].shape:
                    model_state[key] = state["model"][key]
                else:
                    print(f"Skipping {key} due to shape mismatch: {state['model'][key].shape} vs {model_state[key].shape}")
        model.load_state_dict(model_state, strict=False)
        print(f"Loaded base checkpoint with vocabulary size adjustment")

    # swap high-impact matrices first; you can add "q","v" later
    replace_with_svf(model, names=("proj","fc1","fc2"), k=args.svf_rank)

    freeze_all_params(model)
    svf_params, _ = collect_svf_params(model, train_bias=True)
    optimizer = torch.optim.AdamW(svf_params, lr=args.lr, weight_decay=0.0)
    pad_id = tok.pad_token_id

    model.train()
    step = 0
    train_iter = iter(train_dl)
    while step < args.steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_dl)
            batch = next(train_iter)

        x = batch["input_ids"].to(device)
        y = batch["labels"].to(device)

        logits, _ = model(x, y, pad_id=pad_id)
        loss_ce = F.cross_entropy(
            logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
            y[:, 1:].contiguous().view(-1),
            ignore_index=pad_id
        )
        loss_reg = svf_l2_regularizer(model, lamb=args.reg_lambda)
        loss = loss_ce + loss_reg

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(svf_params, 1.0)
        optimizer.step()

        step += 1
        if step % args.log_every == 0:
            print(f"step {step:5d} | loss {loss.item():.4f} | ce {loss_ce.item():.4f} | reg {loss_reg.item():.6f}")

        if step % args.eval_every == 0:
            ppl = evaluate_ppl(model, valid_dl, pad_id, device)
            print(f"[eval] step {step:5d} | valid ppl {ppl:.2f}")

    # save only SVF params
    svf_state = {k: v.cpu() for k, v in model.state_dict().items() if "alpha" in k or k.endswith(".bias")}
    torch.save(svf_state, "svf_dailydialog_state.pt")
    print("Saved SVF state to svf_dailydialog_state.pt")

if __name__ == "__main__":
    main()
