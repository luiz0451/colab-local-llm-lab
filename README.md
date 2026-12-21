# Colab Local LLM Lab

Laboratório para testar e rodar modelos open-weights (LLMs) em GPUs do Google Colab direto do terminal usando o [`colab` CLI](https://github.com/googlecolab/colab-cli).

## Estrutura

- `scripts/check_env.py` — verifica GPU, VRAM, PyTorch, CUDA e disco na VM do Colab.
- `scripts/hf_chat.py` — carrega um modelo do Hugging Face (padrão: `Qwen/Qwen2.5-3B-Instruct`, com suporte opcional a quantização 4-bit) e mede latência/tokens por segundo. Reaproveita o modelo em memória entre execuções no mesmo kernel.
- `requirements.txt` — dependências base (`transformers`, `accelerate`, `bitsandbytes`, `huggingface_hub`).
- `Makefile` — atalhos para subir sessão, instalar dependências, rodar scripts e desligar a VM.

## 1. Autenticação do `colab` CLI

Na primeira vez, autentique o CLI no seu terminal (abre o fluxo OAuth2 no navegador):

```bash
colab sessions
```

Para uso headless via Google Cloud ADC:

```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
colab --auth=adc sessions
```

## 2. Uso rápido

### Sessão persistente (ideal para iterar sem recarregar o modelo)

```bash
# 1. Aloca uma VM com GPU (T4 por padrão; pode passar GPU=L4 ou GPU=A100)
make up

# 2. Verifica a GPU e o ambiente
make check

# 3. Instala as dependências no runtime
make install

# 4. Roda inferência (mantém o modelo carregado no kernel entre chamadas)
make chat

# 5. Trocar modelo ou prompt
colab exec -s llm --env MODEL_ID=Qwen/Qwen2.5-7B-Instruct --env LOAD_IN_4BIT=1 --env PROMPT="Explique quantização 4-bit em 3 frases." -f scripts/hf_chat.py

# 6. Exporta histórico da sessão para notebook (opcional)
make export

# 7. SEMPRE desligue a VM quando terminar para não gastar compute units
make down
```

### Execução efêmera (`colab run`)

Aloca a VM, executa o script e encerra automaticamente ao final:

```bash
make oneshot
# ou diretamente:
colab run --gpu T4 scripts/check_env.py
```

### Modelos com acesso restrito (Gemma, Llama, etc.)

Passe seu token do Hugging Face via `--env` (sem commitar em arquivos):

```bash
colab exec -s llm --env HF_TOKEN="$HF_TOKEN" --env MODEL_ID=google/gemma-2-2b-it -f scripts/hf_chat.py
```
