# Entry points

`prepare_data.py` thực hiện WP03 và tương đương `grast prepare-data`.
Xem `docs/wp03_data.md` để cài extra `data` và chạy nguồn thật/offline.

`train_tokenizer.py --config configs/tokenizer/train.toml` thực hiện WP04, tương đương
`grast train-tokenizer`. Xem `docs/wp04_tokenizer.md`.

`check_model_primitives.py --device cpu` (hoặc `cuda`) chạy probe WP05.1,
ghi run/log/metadata và kết quả forward/backward của embedding/RMSNorm/RoPE.
Xem `docs/wp05_architecture.md`; chưa chạy model hoàn chỉnh hoặc overfit.

`check_attention.py --device cpu` (hoặc `cuda`) chạy probe WP05.2 trên kích thước
candidate: forward/backward, future-token isolation, padding/fully-masked rows.

`check_decoder_block.py --device cpu` (hoặc `cuda`) chạy probe WP05.3: gradients
qua attention/SwiGLU/norms, residual identity, causal/padding isolation ở một block.

`check_causal_lm.py --device cpu` (hoặc `cuda`) chạy full model/loss/count probe WP05.4.
Thêm `--tokenizer PATH` để dùng artifact WP04 với ví dụ pretraining/SFT;
không truyền thì dùng seeded synthetic IDs cho CI. Chưa chạy overfit hoặc pretraining.

`check_architecture.py --device cpu` chạy WP05.5 model nhỏ và 200-step overfit gate;
thêm `--profile candidate --device cuda --tokenizer PATH` để dùng full candidate/codec WP04.
Cấu hình/gate: `configs/experiments/wp05_acceptance.toml`; đây là diagnostic fixed-batch loop,
chưa phải pretraining/SFT trainer cho corpus. Checkpoint lớn được lưu trong run, không vào Git.

`check_kv_cache.py --device cpu` (hoặc `cuda`) chạy WP06.1 KV storage probe với
geometry candidate. `--dtype`/`--max-length` chọn payload layout; chưa chạy cached LM
hoặc profiling latency/VRAM. Xem `docs/wp06_inference.md`.

`check_cached_forward.py --device cpu` (hoặc `cuda`) chạy WP06.2 cached/uncached logits
probe. Optional `--checkpoint PATH --tokenizer PATH` kiểm tra candidate đã overfit ở WP05
với fixture được encode qua codec WP04. Chưa chạy sampling/generation/profiling.

Các entry points training/sample-bank/replay/evaluation đã được triển khai ở WP07-WP10;
xem hướng dẫn tương ứng. `demo.py` hiện gọi `grast demo`, không còn là placeholder.
## WP06.3 generation

`uv run --no-sync python scripts/check_generation.py --device cpu` chạy greedy và
sampled uncached baseline, kiểm tra replay cùng seed, EOS/masks/lengths và global RNG.
Có `--policy configs/sampling/wp06_generation.toml`, `--seed`, `--output-root`;
`--checkpoint <wp05-overfit.pt> --tokenizer <wp04-tokenizer-directory>` dùng model
và codec thật, lưu token IDs và decoded outputs từ authored diagnostic prefixes.
Không phải quality benchmark, cached generation equivalence hoặc profiling.

## WP06.4 cached generation equivalence

`uv run --no-sync python scripts/check_generation_equivalence.py --device cpu`
so hai generation paths thật, active readout logits từng bước, token IDs, masks,
lengths và stop reasons. Có cùng options checkpoint/tokenizer/policy/seed/output-root
như WP06.3; thêm `--position-offset 7` để dịch physical RoPE positions.
Shared setup nằm trong `check_generation.py`; WP06.3 probe vẫn dùng uncached mặc định.
Report WP06.4 là `artifacts/generation_equivalence_report.json`; trace hooks copy
readout logits về CPU, nên không dùng lệnh này để đo latency/VRAM.

## WP06.5 online profiling

`uv run --no-sync python scripts/profile.py --checkpoint PATH/TO/wp05-overfit.pt`
đo hai modes trên ma trận L128/512/1024/2048 theo config/protocol cố định. Lệnh tương
đương là `python -m llm_scratch.inference.profiling`. CPU smoke dùng
`--config configs/experiments/wp06_profiling_smoke.toml`, không báo CPU memory là VRAM.
Xem `docs/wp06_profiling.md` cho scope timing, metrics, context override và artifacts.

## WP07.1 training engine smoke

`uv run --no-sync python -u scripts/check_training_loop.py --device cpu` verify sáu
updates và exact engine resume sau step 2; mọi update/validation/checkpoint luôn in log.
Có `--device cuda --precision float16|bfloat16`; candidate thêm `--profile candidate
--tokenizer PATH/TO/wp04-tokenizer`. Không train corpus ở smoke này. Loss history là
diagnostic same-fixture eval; data cursor/packing/full corpus resume thuộc WP07.2.
Colab tiny notebook: `notebooks/wp07_training_smoke.ipynb`.

## WP07.2 pretraining data/full resume

`prepare_training_data.py --dataset-root PATH --tokenizer PATH --output NEW_PATH
--block-size 1024` chuẩn bị immutable train/validation tokens và manifest, không train.
`check_training_data.py --device cpu` verify packing/order/resume với authored offline
fixtures; real data thêm `--dataset-root PATH --tokenizer PATH`, candidate thêm
`--profile candidate --device cuda --precision bfloat16`. Có `--prepared-root PATH`
và `--block-size` để reuse đúng block contract. Mọi bước train/preprocessing in log.
Xem `docs/wp07_data.md`; long Colab pretraining runner tiếp tục ở WP07.3.

## WP07.3 pretraining runner

`pretrain.py` hiện chạy corpus runner thật. Cần `--config`, `--prepared-root`,
`--tokenizer`, `--device cuda`; dùng `--stop-after 4` để verify ngắn và `--resume PATH`
để tiếp tục đúng recipe/runtime. Mọi update/checkpoint luôn in log.
`check_pretraining_runner.py --device cpu` đối chiếu full state/history trên authored
fixture, bounded2..8 updates. Bundle CLI:
`python -m llm_scratch.data.training_bundle create|extract`.
Notebook `notebooks/wp07_pretraining_colab.ipynb` lưu trực tiếp Drive, mặc định smoke4.
Xem `docs/wp07_pretraining.md` cho lệnh/recovery contract; SFT ở WP07.4 phía dưới.

## WP07.4 CoT SFT

`prepare_sft_data.py` tạo train/validation prompt/reasoning/final và token/mask snapshots
theo WP03/WP04; default chỉ arithmetic. `finetune.py --prepared-root PATH --tokenizer
PATH --init-checkpoint PRETRAIN_FINAL --device cuda --stop-after 4` verify warm-start
và SFT ngắn; bỏ stop flag để chạy budget. Tiếp tục bằng `--resume SFT_LATEST` thay
init-checkpoint. `check_sft.py --device cpu` tạo tiny pretrained fixture và đối chiếu
full4/stop2/resume4 (bounded2..8); không train dài. Bundle:
`python -m llm_scratch.data.sft_bundle --prepared-root PATH --tokenizer PATH --output NEW.zip`.
Xem `docs/wp07_sft.md` và notebooks Colab/Kaggle, luôn stream log.

## WP07.5 checkpoint capability

`evaluate_capability.py --dataset-root PATH --tokenizer PATH --device cuda --split both`
so checkpoint trong inventory cùng frozen pilot, lưu predictions trước scorer-only
gold reads, EM theo difficulty, text samples và stage loss curves. Default chỉ
validation; `--diagnostic-limit` cũng validation-only. `check_capability.py` verify
pipeline với tiny authored fixtures, không đọc checkpoint/pilot thật. Không train
hoặc fit threshold. Xem `docs/wp07_capability.md`.

## WP11.3 demo và reproduction

`python scripts/demo.py --assets configs/demo/selected900.json --prompt "What is 2 plus 3?"`
chạy checkpoint thật, luôn in progress và lưu run/config/token IDs/logs. Có `--mode text`,
`--sample`, `--seed`, `--device cpu|cuda`; không chấm correctness hoặc truyền gold.
`grast reproduce --kit PATH.zip` audit evidence rồi verify hai demo cùng seed.
`scripts/build_demo_kit.py --wheel PATH.whl` đóng gói assets/evidence đã có, không train.
Kit có weights/raw bank, chỉ giữ local. Xem [hướng dẫn](../docs/wp11_demo.md).
