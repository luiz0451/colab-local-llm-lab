"""Inferencia rapida com Hugging Face Transformers no kernel persistente do Colab.

Variaveis de ambiente opcionais (via `colab exec --env CHAVE=VALOR`):
  MODEL_ID         Modelo do Hugging Face (padrao: Qwen/Qwen2.5-3B-Instruct)
  LOAD_IN_4BIT     "1" para quantizacao 4-bit via bitsandbytes (padrao: "0")
  PROMPT           Prompt do usuario
  SYSTEM_PROMPT    Prompt de sistema
  MAX_NEW_TOKENS   Maximo de tokens gerados (padrao: 256)
  TEMPERATURE      Temperatura de amostragem (padrao: 0.7; 0 para greedy)
"""

import os
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
LOAD_IN_4BIT = os.environ.get("LOAD_IN_4BIT", "0") == "1"
PROMPT = os.environ.get(
    "PROMPT",
    "Explique em 3 topicos curtos a diferenca entre FP16, INT8 e 4-bit (NF4) em LLMs.",
)
SYSTEM_PROMPT = os.environ.get(
    "SYSTEM_PROMPT",
    "Voce e um assistente tecnico conciso. Responda em portugues.",
)
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "256"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.7"))

# Reaproveita o modelo carregado no kernel persistente do Colab entre execucoes
_cache_key = (MODEL_ID, LOAD_IN_4BIT)
if globals().get("_LOADED_KEY") != _cache_key:
    print(f"Carregando {MODEL_ID} (4bit={LOAD_IN_4BIT})...")
    t0 = time.perf_counter()

    quant_config = None
    if LOAD_IN_4BIT:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16,
        )

    _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_ID)
    _MODEL = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype="auto" if not LOAD_IN_4BIT else None,
        quantization_config=quant_config,
    )
    _LOADED_KEY = _cache_key
    print(f"Modelo pronto em {time.perf_counter() - t0:.1f}s.")
else:
    print(f"Reaproveitando {MODEL_ID} ja carregado no kernel.")

messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": PROMPT},
]

input_text = _TOKENIZER.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = _TOKENIZER([input_text], return_tensors="pt").to(_MODEL.device)

t1 = time.perf_counter()
with torch.inference_mode():
    output_ids = _MODEL.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=TEMPERATURE > 0,
        temperature=TEMPERATURE if TEMPERATURE > 0 else None,
    )
elapsed = time.perf_counter() - t1

generated_ids = output_ids[0][inputs.input_ids.shape[1] :]
num_tokens = len(generated_ids)
response = _TOKENIZER.decode(generated_ids, skip_special_tokens=True)

print("\n--- Resposta ---")
print(response)
print(f"\n[{num_tokens} tokens em {elapsed:.2f}s -> {num_tokens / max(elapsed, 1e-6):.1f} tok/s]")
