import torch
import argparse
from transformers import GPT2TokenizerFast
from vanilla_transformer import VanillaTransformer

def load_model(checkpoint_path, vocab_size, embed_dim, n_layers, n_heads, dropout, ff_mult, block_size):
    """Load the trained model from checkpoint"""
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
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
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
    parser = argparse.ArgumentParser(description='Generate text from trained VanillaTransformer')
    parser.add_argument('--checkpoint', type=str, required=True, 
                       help='Path to checkpoint file (e.g., checkpoints_vanilla_wt103/ckpt_step20000.pt)')
    parser.add_argument('--prompt', type=str, default='The quick brown fox',
                       help='Starting prompt for generation')
    parser.add_argument('--max_new_tokens', type=int, default=100,
                       help='Maximum number of new tokens to generate')
    parser.add_argument('--temperature', type=float, default=1.0,
                       help='Temperature for sampling (higher = more random)')
    parser.add_argument('--top_k', type=int, default=50,
                       help='Top-k sampling parameter')
    parser.add_argument('--top_p', type=float, default=0.9,
                       help='Top-p (nucleus) sampling parameter')
    parser.add_argument('--model_config', type=str, default='default',
                       help='Model configuration preset (default, large, small)')
    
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
    
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = load_model(
        args.checkpoint,
        vocab_size=len(tokenizer),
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