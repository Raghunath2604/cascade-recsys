.PHONY: install lint fmt test smoke smoke-full prepare train sync-qdrant drift onnx eval interfex all lite serve ui web web-build bench docker-up docker-monitoring docker-train docker-down

install:
	pip install -r requirements.txt

lint:
	ruff check src evaluation tests ui

fmt:
	ruff check --fix src evaluation tests ui

test:
	pytest -q

smoke:            ## ~1 min, no PyTorch needed: synthetic data, SVD retriever, sklearn ranker
	python -m src.cli smoke

smoke-full:       ## full stack on synthetic data: two-tower + Qdrant(local) + LightGBM
	python -m src.cli smoke --set retrieval.type=two_tower --set retrieval.serving_backend=qdrant \
	  --set ranker.type=lightgbm --set two_tower.epochs=2 --set two_tower.batch_size=256 \
	  --set two_tower.extra_negatives=128 --set two_tower.val_users=200

prepare:          ## needs data/raw/{events.csv,item_properties_part*.csv}  (or archive.zip)
	python -m src.cli prepare

train:            ## prepare -> retriever -> features -> indexes -> ranker
	python -m src.cli train

sync-qdrant:      ## upload artifacts/index_T2.npz into the Qdrant server ($QDRANT_URL)
	python -m src.cli sync-qdrant

eval:             ## ablation + A/B(CUPED) + off-policy evaluation + interfex + in-process benchmark
	python -m src.cli ablation && python -m src.cli experiment && python -m src.cli ope && python -m src.cli interfex && python -m src.cli benchmark

interfex:         ## run Interfex 4-world validation, peeking study, cluster sweep & RetailRocket audit
	python -m src.cli interfex

all:
	python -m src.cli all

lite:             ## whole pipeline without PyTorch/LightGBM/Qdrant/Redis
	python -m src.cli all --lite

serve:
	uvicorn src.api:app --host 0.0.0.0 --port 8000 --workers 1

ui:
	streamlit run ui/app.py

web:
	cd web && npm run dev

web-build:
	cd web && npm run typecheck && npm run build

drift:
	python -m src.cli drift

onnx:
	python -m src.cli export-onnx

bench:            ## needs the API running (make serve / docker-up)
	python -m evaluation.benchmark --mode http

docker-up:
	docker compose up -d --build

docker-monitoring:
	docker compose --profile monitoring up -d --build

docker-train:
	docker compose --profile train run --rm trainer

docker-down:
	docker compose --profile monitoring down
