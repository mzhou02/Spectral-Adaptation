import torch
import argparse
from transformers import GPT2TokenizerFast
from vanilla_transformer import VanillaTransformer
from svd_ft import replace_with_svf

def load_svf_model(base_checkpoint_path, svf_state_path, vocab_size, embed_dim, n_layers, n_heads, dropout, ff_mult, block_size, svf_rank=None):
    """Load the SVD fine-tuned model"""
    # Create base model
    model = VanillaTransformer(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        dropout=dropout,
        ff_mult=ff_mult,
        block_size=block_size,
        tie_weights=True
    )
    
    # Load base checkpoint
    print(f"Loading base model from {base_checkpoint_path}...")
    base_checkpoint = torch.load(base_checkpoint_path, map_location='cpu')
    
    # Handle vocabulary size mismatch
    model_state = model.state_dict()
    for key in base_checkpoint["model"]:
        if key in model_state:
            if base_checkpoint["model"][key].shape == model_state[key].shape:
                model_state[key] = base_checkpoint["model"][key]
            else:
                print(f"Skipping {key} due to shape mismatch: {base_checkpoint['model'][key].shape} vs {model_state[key].shape}")
    
    model.load_state_dict(model_state, strict=False)
    print("Base model loaded successfully")
    
    # Apply SVD fine-tuning
    print("Applying SVD fine-tuning...")
    replace_with_svf(model, names=("proj", "fc1", "fc2"), k=svf_rank)
    
    # Load SVD fine-tuned parameters
    print(f"Loading SVD parameters from {svf_state_path}...")
    svf_state = torch.load(svf_state_path, map_location='cpu')
    
    # Update model with SVD parameters
    model_state = model.state_dict()
    for key in svf_state:
        if key in model_state:
            model_state[key] = svf_state[key]
        else:
            print(f"Warning: SVD parameter {key} not found in model")
    
    model.load_state_dict(model_state, strict=False)
    print("SVD fine-tuned model loaded successfully")
    
    return model

def generate_text(model, tokenizer, prompt, max_new_tokens=100, temperature=1.0, top_k=50, top_p=0.9):
    """Generate text from the model"""
    model.eval()
    
    # Tokenize the prompt
    input_ids = tokenizer.encode(prompt, return_tensors='pt')
    
    # Move input to the same device as the model
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    
    # Generate
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids, 
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )
    
    # Decode the generated text
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    return generated_text

def main():
    parser = argparse.ArgumentParser(description='Generate text from SVD fine-tuned VanillaTransformer')
    parser.add_argument('--base_checkpoint', type=str, required=True,
                       help='Path to base checkpoint file (e.g., checkpoints_vanilla_wt103/ckpt_step200000.pt)')
    parser.add_argument('--svf_state', type=str, default='svf_dailydialog_state.pt',
                       help='Path to SVD fine-tuned state file')
    parser.add_argument('--prompt', type=str, default='[USER] Hello, how are you? [/USR]',
                       help='Starting prompt for generation')
    parser.add_argument('--max_new_tokens', type=int, default=100,
                       help='Maximum number of new tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.8,
                       help='Temperature for sampling (higher = more random)')
    parser.add_argument('--top_k', type=int, default=50,
                       help='Top-k sampling parameter')
    parser.add_argument('--top_p', type=float, default=0.9,
                       help='Top-p (nucleus) sampling parameter')
    parser.add_argument('--svf_rank', type=int, default=None,
                       help='SVD rank for parameter reduction')
    parser.add_argument('--model_config', type=str, default='default',
                       help='Model configuration preset')
    
    args = parser.parse_args()
    
    # Model configuration presets
    configs = {
        'default': {
            'embed_dim': 768,
            'n_layers': 12,
            'n_heads': 12,
            'dropout': 0.1,
            'ff_mult': 4,
            'block_size': 512
        },
        'large': {
            'embed_dim': 1024,
            'n_layers': 24,
            'n_heads': 16,
            'dropout': 0.1,
            'ff_mult': 4,
            'block_size': 512
        },
        'small': {
            'embed_dim': 512,
            'n_layers': 6,
            'n_heads': 8,
            'dropout': 0.1,
            'ff_mult': 4,
            'block_size': 512
        }
    }
    
    config = configs[args.model_config]
    
    # Load tokenizer
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Add special tokens for conversation format
    special_tokens = ["[USER]", "[SYS]", "[/USR]", "[/SYS]"]
    tokenizer.add_tokens(special_tokens, special_tokens=False)
    
    # Load SVD fine-tuned model
    model = load_svf_model(
        args.base_checkpoint,
        args.svf_state,
        vocab_size=len(tokenizer),
        svf_rank=args.svf_rank,
        **config
    )
    
    # Move to GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    
    print(f"Model loaded on {device}")
    print(f"Generating text with prompt: '{args.prompt}'")
    print(f"Max new tokens: {args.max_new_tokens}")
    print(f"Temperature: {args.temperature}")
    print("-" * 50)
    
    # Generate text
    generated_text = generate_text(
        model, 
        tokenizer, 
        args.prompt, 
        args.max_new_tokens, 
        args.temperature,
        args.top_k,
        args.top_p
    )
    
    print("Generated text:")
    print(generated_text)
    print("-" * 50)

if __name__ == "__main__":
    main() 