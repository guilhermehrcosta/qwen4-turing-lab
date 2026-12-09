PYTHON ?= python3
QUANT ?= UD-IQ4_XS
MODEL ?= models/$(QUANT)/Qwen4-35B-A3B-$(QUANT)-00001-of-00002.gguf
CTX ?= 65536
PORT ?= 8080
LABEL ?= baseline-ik-llama
API_URL ?= http://127.0.0.1:$(PORT)/v1/chat/completions
NGL ?= 99
NCMOE ?= 40
CUDA_ARCH ?= auto
FORCE ?= 0
PROFILE_FILE := results/.hardware_profile.json

.PHONY: help check-profile setup install download download-help doctor doctor-json estimate dry server cli chat web full bench bench-baseline quality quality-check compare privacy-check clean

help:
	@echo ""
	@echo "  qwen4-turing-lab — Comandos disponiveis"
	@echo "  -----------------------------------------------------------------------"
	@echo "  [1. Diagnostico]"
	@echo "  make doctor            Inspeciona GPU, VRAM, CPU, RAM, NVMe e estima tok/s"
	@echo "  make estimate          Tabela de quantizacoes (VRAM/RAM/NVMe vs qualidade)"
	@echo "  make dry               Simula as flags seguras e explica cada uma (CTX=$(CTX))"
	@echo ""
	@echo "  [2. Instalacao & Modelo]"
	@echo "  make setup             Clona, aplica patch SM 7.5, compila ik_llama.cpp e cria .venv"
	@echo "  make install           Alias de make setup"
	@echo "  make download          Baixa Qwen4-35B-A3B + Engram em models/ (QUANT=$(QUANT))"
	@echo ""
	@echo "  [3. Uso Diario — aceita CTX=32768|65536|131072 e PORT=8080]"
	@echo "  make cli               Chat TUI no terminal com telemetria (sobe servidor se precisar)"
	@echo "  make chat              Alias de make cli"
	@echo "  make web               Sobe o servidor local e abre a interface Web no navegador"
	@echo "  make full              Sobe o servidor + abre Web no navegador + Chat TUI no terminal"
	@echo "  make server            Sobe apenas o servidor API OpenAI-compatible em foreground"
	@echo ""
	@echo "  [4. Benchmark, Qualidade & Seguranca]"
	@echo "  make bench             Roda benchmark protegido (cgroup + -dple -dexp + choom)"
	@echo "  make quality           Roda suite de 8 prompts de qualidade contra o servidor local"
	@echo "  make compare           Compara JSONs de benchmark em results/ lado a lado"
	@echo "  make privacy-check     Garante zero paths pessoais ou segredos antes do git push"
	@echo "  make clean             Remove caches temporarios Python"
	@echo ""

doctor:
	@$(PYTHON) scripts/doctor.py --mode doctor

doctor-json:
	@$(PYTHON) scripts/doctor.py --mode doctor --json

estimate:
	@$(PYTHON) scripts/doctor.py --mode estimate

dry:
	@$(PYTHON) scripts/run_safe.py --model "$(MODEL)" --port "$(PORT)" --ctx "$(CTX)" --dry-run

check-profile:
	@if [ "$(FORCE)" != "1" ]; then \
		if [ ! -f "$(PROFILE_FILE)" ]; then \
			echo ""; \
			echo "[BLOQUEADO] Rode 'make doctor' antes de instalar ou baixar modelos!"; \
			echo "Motivo: o doctor valida sua VRAM, RAM, NVMe e espaco em disco para evitar"; \
			echo "compilar CUDA ou baixar 30 GB à toa numa maquina incompatível."; \
			echo "  -> Execute: make doctor"; \
			echo "  -> (Para pular manualmente: make setup FORCE=1)"; \
			echo ""; \
			exit 1; \
		fi; \
		$(PYTHON) -c "import json, sys; p = json.load(open('$(PROFILE_FILE)')); \
			print('[INFO] Perfil verificado:', p.get('gpu_name'), '| Quant sugerido:', p.get('recommended_quant'), '| CUDA_ARCH:', p.get('recommended_cuda_arch')); \
			(not p.get('feasible', True)) and (print('[AVISO] O diagnostico encontrou bloqueios:', '; '.join(p.get('blockers', []))), print('Use FORCE=1 se quiser continuar mesmo assim.'), sys.exit(1))"; \
	fi

install: setup

setup: check-profile
	@echo "[1/3] Verificando pre-requisitos..."
	@command -v cmake >/dev/null 2>&1 || { \
		echo "[ERRO] cmake nao encontrado. No Ubuntu/Debian rode:"; \
		echo "  sudo apt update && sudo apt install -y cmake ninja-build nvidia-cuda-toolkit libcurl4-openssl-dev"; \
		exit 1; \
	}
	@mkdir -p third_party
	@if [ ! -d third_party/ik_llama.cpp ]; then \
		git clone https://github.com/ikawrakow/ik_llama.cpp.git third_party/ik_llama.cpp; \
	else \
		echo "[INFO] third_party/ik_llama.cpp ja existe (mantendo estado atual)"; \
	fi
	@if git -C third_party/ik_llama.cpp apply --check ../../patches/ik_llama_sm75_bf16.patch 2>/dev/null; then \
		echo "[INFO] Aplicando patch de compatibilidade Turing SM 7.5 (BF16)..."; \
		git -C third_party/ik_llama.cpp apply ../../patches/ik_llama_sm75_bf16.patch; \
	fi
	@echo "[2/3] Compilando ik_llama.cpp..."
	@ARCH="$(CUDA_ARCH)"; \
	if [ "$$ARCH" = "auto" ]; then \
		if command -v nvidia-smi >/dev/null 2>&1 && command -v nvcc >/dev/null 2>&1; then \
			ARCH=$$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .'); \
			echo "[INFO] GPU NVIDIA detectada -> CUDA_ARCH=$$ARCH"; \
		else \
			ARCH="cpu"; \
			echo "[INFO] Compilando modo CPU-only (sem nvcc/GPU NVIDIA detectada)"; \
		fi; \
	fi; \
	if [ "$$ARCH" = "cpu" ]; then \
		cmake -B third_party/ik_llama.cpp/build -S third_party/ik_llama.cpp \
			-DGGML_CUDA=OFF -DGGML_NATIVE=ON -DGGML_BLAS=OFF; \
	else \
		command -v nvcc >/dev/null 2>&1 || { echo "[ERRO] nvcc nao instalado (instale nvidia-cuda-toolkit)."; exit 1; }; \
		cmake -B third_party/ik_llama.cpp/build -S third_party/ik_llama.cpp \
			-DGGML_CUDA=ON -DGGML_NATIVE=ON -DGGML_BLAS=OFF \
			-DCMAKE_CUDA_ARCHITECTURES=$$ARCH; \
	fi
	@cmake --build third_party/ik_llama.cpp/build --config Release -j$$(nproc) \
		--target llama-server llama-cli llama-bench
	@echo "[3/3] Preparando .venv isolado com huggingface_hub..."
	@if [ ! -x .venv/bin/hf ]; then \
		$(PYTHON) -m venv .venv && .venv/bin/pip install -q -U huggingface_hub; \
	fi
	@echo "[OK] Setup concluido! Proximo passo: make download (QUANT=UD-IQ4_XS ou UD-IQ2_XXS)"

download: check-profile
	@test -x .venv/bin/hf || { echo "[ERRO] Rode 'make setup' primeiro para criar .venv com hf CLI."; exit 1; }
	@Q="$(QUANT)"; \
	if [ -f "$(PROFILE_FILE)" ] && [ "$(origin QUANT)" = "file" ]; then \
		Q=$$($(PYTHON) -c "import json; print(json.load(open('$(PROFILE_FILE)')).get('recommended_quant', '$(QUANT)'))"); \
	fi; \
	echo "[INFO] Baixando unsloth/Qwen4-35B-A3B-GGUF ($$Q + Engram) em models/..."; \
	.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF --include "$$Q/*" --local-dir models/

download-help:
	@echo ""
	@echo "  Exemplos de download (a pasta models/ e ignorada pelo Git):"
	@echo "    make download                     # Padrao: UD-IQ4_XS (~29.8 GiB, recomendado p/ 32GB RAM)"
	@echo "    make download QUANT=UD-IQ3_XXS    # Intermediario (~26 GiB)"
	@echo "    make download QUANT=UD-IQ2_XXS    # Mais leve (~23 GiB, p/ 16GB RAM)"
	@echo ""

server:
	@$(PYTHON) scripts/run_safe.py --model "$(MODEL)" --port "$(PORT)" --ctx "$(CTX)"

cli:
	@$(PYTHON) scripts/chat_tui.py \
		--url "http://127.0.0.1:$(PORT)" \
		--model "$(MODEL)" \
		--port "$(PORT)" \
		--ctx "$(CTX)" \
		--ensure-server

chat: cli

full:
	@$(PYTHON) scripts/chat_tui.py \
		--url "http://127.0.0.1:$(PORT)" \
		--model "$(MODEL)" \
		--port "$(PORT)" \
		--ctx "$(CTX)" \
		--ensure-server \
		--open-browser

web:
	@echo "[INFO] Subindo servidor em http://127.0.0.1:$(PORT) (CTX=$(CTX)) e abrindo navegador..."
	@(sleep 5 && if [ -n "$$DISPLAY$$WAYLAND_DISPLAY" ] && command -v xdg-open >/dev/null 2>&1; then \
		nohup xdg-open "http://127.0.0.1:$(PORT)" >/dev/null 2>&1 & \
	fi) &
	@$(PYTHON) scripts/run_safe.py --model "$(MODEL)" --port "$(PORT)" --ctx "$(CTX)"

bench: bench-baseline

bench-baseline:
	@$(PYTHON) scripts/bench_baseline.py \
		--model "$(MODEL)" \
		--label "$(LABEL)" \
		--ngl "$(NGL)" \
		--ncmoe "$(NCMOE)"

quality: quality-check

quality-check:
	@$(PYTHON) scripts/quality_eval.py \
		--api-url "$(API_URL)" \
		--label "quality-$(LABEL)"

compare:
	@$(PYTHON) scripts/compare_runs.py

privacy-check:
	@echo "[INFO] Verificando possiveis paths pessoais ou chaves em arquivos rastreados..."
	@! grep -rnE '(/home/[a-zA-Z0-9._-]+|/Users/[a-zA-Z0-9._-]+|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY)' \
		README.md Makefile .env.example docs/ scripts/ eval/ engine/ patches/
	@echo "[OK] Nenhum path pessoal ou segredo encontrado!"

clean:
	@rm -rf scripts/__pycache__
