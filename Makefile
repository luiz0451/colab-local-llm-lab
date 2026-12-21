SESSION ?= llm
GPU ?= T4

.PHONY: up down status sessions check install chat oneshot export url

up:
	colab new -s $(SESSION) --gpu $(GPU)

down:
	colab stop -s $(SESSION)

status:
	colab status -s $(SESSION)

sessions:
	colab sessions

check:
	colab exec -s $(SESSION) -f scripts/check_env.py

install:
	colab install -s $(SESSION) -r requirements.txt

chat:
	colab exec -s $(SESSION) -f scripts/hf_chat.py

oneshot:
	colab run --gpu $(GPU) scripts/check_env.py

export:
	mkdir -p outputs
	colab log -s $(SESSION) -o outputs/$(SESSION).ipynb

url:
	colab url -s $(SESSION)
