PYTHON ?= python3
QUANT ?=
MODEL ?=
REPO ?=
FILE ?=
CTX ?= 0
KV_PROFILE ?=
PORT ?= 0
LABEL ?= baseline-ik-llama
API_URL ?= http://127.0.0.1:8080/v1/chat/completions
QUALITY_MODE ?= short
LONG_TOKENS ?= 16384
NGL ?= 99
NCMOE ?= 40
FORCE ?= 0
NAME ?=
YES ?= 0
PROFILE_FILE := results/.hardware_profile.json

.PHONY: help setup install config download doctor doctor-json estimate dry server cli chat cli-big big-ctx cli-fast fast-ctx web full bench bench-baseline quality quality-check quality-long quality-all roofline compare privacy-check clean list-models clean-models

help:
	@echo ""
	@echo "  qwen4-turing-lab — Comandos disponiveis"
	@echo "  -----------------------------------------------------------------------"
	@echo "  [1. Primeiros Passos — Wizard TUI interativo]"
	@echo "  make setup             Wizard passo a passo: diagnostico, quant, CTX, build e download"
	@echo "  make install           Alias de make setup"
	@echo "  make config            Altera contexto padrao (32k/64k/128k/256k), quant e folga de RAM"
	@echo ""
	@echo "  [2. Uso Diario — 1 comando so, usa o perfil salvo (altere na hora com /config)]"
	@echo "  make cli               Chat TUI no terminal com telemetria (usa perfil salvo em /config)"
	@echo "  make chat              Alias de make cli"
	@echo "  make big-ctx           Chat TUI direto em 256k na VRAM (IQ4_NL + -ictk q8_0, ~31.5 tok/s)"
	@echo "  make fast-ctx          Chat TUI direto em 32k com ClassLRU maximo (~40-41 tok/s)"
	@echo "  make web               Sobe o servidor seguro e abre a interface Web no navegador"
	@echo "  make full              Sobe o servidor + abre Web no navegador + Chat TUI no terminal"
	@echo "  make server            Sobe apenas a API local OpenAI-compatible (127.0.0.1:$(PORT))"
	@echo ""
	@echo "  [3. Diagnostico, Benchmark & Qualidade]"
	@echo "  make doctor            Diagnostico nao-interativo da maquina + viabilidade"
	@echo "  make estimate          Tabela de quantizacoes (VRAM/RAM/NVMe vs qualidade)"
	@echo "  make dry               Opcional: mostra as flags geradas sem subir nada"
	@echo "  make download          Baixa o quant configurado (ou QUANT=UD-IQ2_XXS)"
	@echo "  make download REPO=<org/repo> FILE=<arquivo.gguf>  Baixa qualquer GGUF do Hugging Face"
	@echo "                         (depois: make cli MODEL=models/<repo>/<arquivo.gguf>)"
	@echo "  make bench             Benchmark protegido (cgroup + -dple -dexp + choom)"
	@echo "  make quality           Suite de 8 prompts rapidos de qualidade contra o servidor local"
	@echo "  make quality-long      Suite de contexto longo (~$(LONG_TOKENS) tokens: recall, distratores K, temporal, multi-hop V, code)"
	@echo "  make quality-all       Roda suite rapida (8) + contexto longo (6) na mesma execucao"
	@echo "  make roofline          Compila e roda o micro-benchmark CUDA/DDR4/NVMe (Fase 2 PoC, so Linux+NVIDIA)"
	@echo "  make compare           Compara JSONs de benchmark em results/ lado a lado"
	@echo "  make privacy-check     Garante zero paths pessoais ou segredos antes do git push"
	@echo "  make clean             Remove caches temporarios Python"
	@echo "  make list-models       Lista os modelos baixados em models/ e o espaco que ocupam"
	@echo "  make clean-models      Apaga TODOS os modelos de models/ (pede confirmacao; YES=1 pula)"
	@echo "  make clean-models NAME=UD-IQ4_XS  Apaga so uma pasta de models/"
	@echo ""
	@echo "  Plataformas: Linux (CUDA/CPU, ik_llama.cpp) e macOS Apple Silicon (Metal, llama.cpp)."
	@echo "  O setup detecta o sistema e escolhe engine/flags automaticamente."
	@echo ""

install: setup

setup:
	@$(PYTHON) scripts/setup_wizard.py

config:
	@$(PYTHON) scripts/setup_wizard.py --config-only

doctor:
	@$(PYTHON) scripts/doctor.py --mode doctor --ctx "$(CTX)"

doctor-json:
	@$(PYTHON) scripts/doctor.py --mode doctor --json

estimate:
	@$(PYTHON) scripts/doctor.py --mode estimate

dry:
	@$(PYTHON) scripts/run_safe.py --model "$(MODEL)" --port "$(PORT)" --ctx "$(CTX)" --kv-profile "$(KV_PROFILE)" --dry-run

download:
	@if [ -n "$(REPO)" ]; then \
		test -x .venv/bin/hf || { echo "[ERRO] Rode 'make setup' primeiro para criar .venv com hf CLI."; exit 1; }; \
		if [ -z "$(FILE)" ]; then echo "[ERRO] Informe FILE=<arquivo.gguf> (ex.: FILE=Qwen3.5-9B-Q4_K_M.gguf)"; exit 1; fi; \
		DEST="models/$$(basename "$(REPO)")"; \
		echo "[INFO] Baixando $(REPO) ($(FILE)) em $$DEST/..."; \
		.venv/bin/hf download "$(REPO)" --include "$(FILE)" --local-dir "$$DEST" || exit 1; \
		echo "[OK] Rode: make cli MODEL=$$DEST/$(FILE)"; \
	else \
		if [ "$(FORCE)" != "1" ] && [ ! -f "$(PROFILE_FILE)" ]; then \
			echo "[BLOQUEADO] Rode 'make setup' ou 'make doctor' antes de baixar 30 GB."; \
			echo "            (Ou force com: make download FORCE=1 QUANT=UD-IQ4_XS)"; \
			exit 1; \
		fi; \
		test -x .venv/bin/hf || { echo "[ERRO] Rode 'make setup' primeiro para criar .venv com hf CLI."; exit 1; }; \
		Q="$(QUANT)"; \
		if [ -z "$$Q" ] && [ -f "$(PROFILE_FILE)" ]; then \
			Q=$$($(PYTHON) -c "import json; print(json.load(open('$(PROFILE_FILE)')).get('recommended_quant', 'UD-IQ4_XS'))"); \
		fi; \
		Q=$${Q:-UD-IQ4_XS}; \
		echo "[INFO] Baixando unsloth/Qwen4-35B-A3B-GGUF ($$Q + Engram) em models/..."; \
		.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF --include "$$Q/*" --local-dir models/; \
	fi

server:
	@$(PYTHON) scripts/run_safe.py --model "$(MODEL)" --port "$(PORT)" --ctx "$(CTX)" --kv-profile "$(KV_PROFILE)"

cli:
	@$(PYTHON) scripts/chat_tui.py \
		--model "$(MODEL)" \
		--port "$(PORT)" \
		--ctx "$(CTX)" \
		--kv-profile "$(KV_PROFILE)" \
		--ensure-server

chat: cli

cli-big: big-ctx

big-ctx:
	@$(PYTHON) scripts/chat_tui.py \
		--model "$(MODEL)" \
		--port "$(PORT)" \
		--ctx 262144 \
		--kv-profile auto \
		--ensure-server

cli-fast: fast-ctx

fast-ctx:
	@$(PYTHON) scripts/chat_tui.py \
		--model "$(MODEL)" \
		--port "$(PORT)" \
		--ctx 32768 \
		--kv-profile auto \
		--ensure-server

full:
	@$(PYTHON) scripts/chat_tui.py \
		--model "$(MODEL)" \
		--port "$(PORT)" \
		--ctx "$(CTX)" \
		--kv-profile "$(KV_PROFILE)" \
		--ensure-server \
		--open-browser

web:
	@$(PYTHON) scripts/run_safe.py --model "$(MODEL)" --port "$(PORT)" --ctx "$(CTX)" --kv-profile "$(KV_PROFILE)" --open-browser

bench: bench-baseline

bench-baseline:
	@M="$(MODEL)"; \
	if [ -z "$$M" ]; then \
		Q="UD-IQ4_XS"; \
		if [ -f "$(PROFILE_FILE)" ]; then \
			Q=$$($(PYTHON) -c "import json; print(json.load(open('$(PROFILE_FILE)')).get('recommended_quant', 'UD-IQ4_XS'))"); \
		fi; \
		M="models/$$Q/Qwen4-35B-A3B-$$Q-00001-of-00002.gguf"; \
	fi; \
	$(PYTHON) scripts/bench_baseline.py \
		--model "$$M" \
		--label "$(LABEL)" \
		--ngl "$(NGL)" \
		--ncmoe "$(NCMOE)"

quality: quality-check

quality-check:
	@$(PYTHON) scripts/quality_eval.py \
		--api-url "$(API_URL)" \
		--mode "$(QUALITY_MODE)" \
		--long-tokens "$(LONG_TOKENS)" \
		--label "quality-$(LABEL)"

quality-long:
	@$(PYTHON) scripts/quality_eval.py \
		--api-url "$(API_URL)" \
		--mode long \
		--long-tokens "$(LONG_TOKENS)" \
		--label "quality-long-$(LABEL)"

quality-all:
	@$(PYTHON) scripts/quality_eval.py \
		--api-url "$(API_URL)" \
		--mode all \
		--long-tokens "$(LONG_TOKENS)" \
		--label "quality-all-$(LABEL)"

compare:
	@$(PYTHON) scripts/compare_runs.py

roofline:
	@if [ "$$(uname -s)" = "Darwin" ]; then \
		echo "[INFO] make roofline mede CUDA/DDR4 (GTX 1660 SUPER) e nao se aplica ao Apple Silicon."; \
		echo "       No Mac use: make bench (decode/prefill reais via llama.cpp + Metal)."; \
		exit 0; \
	fi
	@command -v nvcc >/dev/null 2>&1 || { echo "[ERRO] nvcc (CUDA Toolkit) necessario para make roofline."; exit 1; }
	@ARCH=$$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .'); \
	echo "[INFO] Compilando engine/poc/roofline_bench.cu para sm_$$ARCH..."; \
	nvcc -arch=sm_$$ARCH -O3 -Xcompiler "-O3 -march=native -fopenmp" \
		engine/poc/roofline_bench.cu -o engine/poc/roofline_bench && \
	./engine/poc/roofline_bench

privacy-check:
	@echo "[INFO] Verificando possiveis paths pessoais ou chaves em arquivos rastreados..."
	@! grep -rnE '(/home/[a-zA-Z0-9._-]+|/Users/[a-zA-Z0-9._-]+|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY)' \
		README.md Makefile .env.example docs/ scripts/ eval/ engine/ patches/ --exclude=roofline_bench --exclude-dir=__pycache__
	@echo "[OK] Nenhum path pessoal ou segredo encontrado!"

clean:
	@rm -rf scripts/__pycache__

list-models:
	@if [ -z "$$(find models -mindepth 1 -maxdepth 1 -type d ! -name .cache)" ]; then \
		echo "[INFO] Nenhum modelo em models/."; \
	else \
		find models -mindepth 1 -maxdepth 1 -type d ! -name .cache -exec du -sh {} +; \
	fi

clean-models:
	@if [ -n "$(NAME)" ]; then \
		case "$(NAME)" in */*|.|..|.gitkeep|*[*?]*) echo "[ERRO] NAME deve ser so o nome de uma pasta em models/ (veja: make list-models)"; exit 1;; esac; \
		[ -e "models/$(NAME)" ] || { echo "[ERRO] models/$(NAME) nao existe. Veja: make list-models"; exit 1; }; \
		echo "[INFO] Sera apagado (sem lixeira, nao da para desfazer):"; \
		du -sh "models/$(NAME)"; \
	else \
		[ -n "$$(find models -mindepth 1 -maxdepth 1 ! -name .gitkeep)" ] || { echo "[INFO] Nenhum modelo em models/."; exit 0; }; \
		echo "[INFO] Sera apagado TUDO em models/ (sem lixeira, nao da para desfazer):"; \
		find models -mindepth 1 -maxdepth 1 ! -name .gitkeep -exec du -sh {} +; \
	fi; \
	if [ "$(YES)" != "1" ]; then \
		printf "Confirmar? [s/N] "; read -r ans; \
		case "$$ans" in s|S|sim|SIM|y|Y) ;; *) echo "[CANCELADO] Nada foi apagado."; exit 0;; esac; \
	fi; \
	if [ -n "$(NAME)" ]; then \
		rm -rf -- "models/$(NAME)"; \
	else \
		find models -mindepth 1 -maxdepth 1 ! -name .gitkeep -exec rm -rf -- {} +; \
	fi; \
	echo "[OK] Espaco liberado. Restante em models/:"; \
	du -sh models
