#!/usr/bin/env python3
"""
Brie Chat Interface - A cheese-themed Flask app for testing Brie models
"""

from flask import Flask, render_template, request, jsonify, stream_with_context, Response
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import json
import os

app = Flask(__name__)

# Global model and tokenizer
model = None
tokenizer = None
current_model_path = None

# Model configurations
BASE_MODELS = {
    "Qwen/Qwen2.5-3B-Instruct": "Qwen2.5 3B (Baseline)",
    "meta-llama/Llama-3.2-3B-Instruct": "Llama 3.2 3B (Baseline)",
}

def is_base_model(model_path):
    """Check if the model path is a base model from HuggingFace"""
    return model_path in BASE_MODELS

def load_model(model_path="runs/brie-v2-3b"):
    """Load either a PEFT adapter model or a base model"""
    global model, tokenizer, current_model_path

    if current_model_path == model_path and model is not None:
        return  # Already loaded

    print(f"Loading model from {model_path}...")

    # Suppress warnings
    import warnings
    warnings.filterwarnings("ignore", message=".*copying from a non-meta parameter.*")
    warnings.filterwarnings("ignore", message=".*torch_dtype.*deprecated.*")

    # Check if running on MPS (Apple Silicon)
    is_mps = torch.backends.mps.is_available()

    if is_base_model(model_path):
        # Load base model directly
        print(f"Loading base model: {BASE_MODELS[model_path]}")
        if is_mps:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map={"": "mps"},
                torch_dtype=torch.float16,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    else:
        # Load PEFT adapter model
        print(f"Loading PEFT adapter model from {model_path}")

        if is_mps:
            # For MPS, load to MPS device directly
            model = AutoPeftModelForCausalLM.from_pretrained(
                model_path,
                device_map={"": "mps"},
                torch_dtype=torch.float16,
            )
        else:
            # For other devices, use auto device mapping
            model = AutoPeftModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )
        tokenizer = AutoTokenizer.from_pretrained(model_path)

    current_model_path = model_path
    print("Model loaded successfully!")

def generate_response(messages, temperature=0.75, max_tokens=512):
    """Generate a response from the model"""
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    # Check if running on MPS and adjust sampling strategy
    is_mps = torch.backends.mps.is_available() and model.device.type == "mps"

    try:
        if is_mps and temperature > 0:
            # For MPS with sampling, use epsilon for numerical stability
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=max(temperature, 0.1),  # Ensure temperature isn't too low
                do_sample=True,
                top_p=0.95,
                top_k=50,  # Add top_k for stability
                epsilon_cutoff=1e-6,  # Add epsilon for numerical stability
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        else:
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True if temperature > 0 else False,
                top_p=0.95 if temperature > 0 else None,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
    except (ValueError, RuntimeError) as e:
        # Fallback to greedy decoding if sampling fails
        print(f"Sampling failed ({e}), falling back to greedy decoding")
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )

    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )
    return response

@app.route('/')
def index():
    """Serve the main chat interface"""
    return render_template('chat.html')

@app.route('/chat', methods=['POST'])
def chat():
    """Handle chat requests"""
    data = request.json
    messages = data.get('messages', [])
    temperature = data.get('temperature', 0.75)
    max_tokens = data.get('max_tokens', 512)

    try:
        response = generate_response(messages, temperature, max_tokens)
        return jsonify({'response': response, 'success': True})
    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/switch_model', methods=['POST'])
def switch_model():
    """Switch between different Brie model versions"""
    data = request.json
    model_path = data.get('model_path', 'runs/brie-v2-3b')

    try:
        load_model(model_path)
        return jsonify({'success': True, 'model': model_path})
    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500

if __name__ == '__main__':
    # Available models
    available_models = [
        "runs/brie-v2-3b",      # Qwen2.5 3B
        "runs/brie-llama-3b",   # Llama 3.2 3B
        "runs/brie-v2-0.5b",    # Qwen2.5 0.5B
    ]

    # Load default model on startup
    default_model = "runs/brie-v2-3b"
    print(f"\nLoading default model: {default_model}")
    print(f"Available models: {', '.join(available_models)}")
    load_model(default_model)

    # Run the app
    print("\n🧀 Brie Chat Interface")
    print("=" * 50)
    print("Starting server at http://localhost:5001")
    print("=" * 50)

    app.run(debug=True, port=5001, host='0.0.0.0')
