# GRAST

Repository cho nghiên cứu LLM from scratch theo Hướng C: reasoning và test-time compute.

**Trạng thái: WP01+WP02 baseline; WP03 data và WP04 tokenizer đã triển khai.** Đã có config,
seed, metadata/logs, checkpoint RNG; dataset preparation, benchmark toán, answer extraction,
split/dedup, fixed pilot và byte BPE tự viết. WP05 đã nghiệm thu kiến trúc;
WP06 đã nghiệm thu KV cache, generation và profiling thực đo. Confidence stopping
chưa implement. WP07 chia 5 phase; WP07.1–4 có engine
AdamW/scheduler/AMP/accumulation, WP03/WP04 packing, validation và full data resume,
đã verify smoke ngắn:
[kế hoạch và cách dùng](docs/wp07_training.md). Đã có [corpus pretraining runner](docs/wp07_pretraining.md),
periodic checkpoints, loss curves và notebook Colab luôn in log. Đã nhận/verify checkpoint
pretraining 2.000 updates T4 (validation loss1,56740). [CoT SFT](docs/wp07_sft.md) có
data/masking, pretrained warm-start, runner và Colab/Kaggle notebooks. Đã nhận/verify
SFT 500 updates T4 (target validation loss 0,54306). [WP07.5](docs/wp07_capability.md)
đã có checkpoint/text generation, loss curves và full fixed pilot: SFT đúng **1/150 test
(0,67%)**, format100%; [kết quả/audit](docs/wp07_5_validation.md). Hạ tầng WP07 đủ
artifacts nghiệm thu chức năng; baseline reasoning còn yếu, confidence stopping chưa triển khai.
Chạy nền Kaggle có [notebook và hướng dẫn riêng](docs/wp07_kaggle.md).
WP07.6.1 bổ sung [copy/arithmetic overfit và sampled validation coverage](docs/wp07_feasibility.md)
để kiểm tra feasibility: train64/64, authored val copy1/8 và arithmetic0/8;
coverage@16 của SFT gốc5/30 câu nhưng chỉ5/480 candidates đúng.
[Báo cáo WP07.6.1](docs/wp07_6_1_validation.md); không dùng lại test để chọn recipe.
WP07.6.2 có [curriculum data/runner và Colab](docs/wp07_curriculum.md):13.976 train,
3.361 validation, ba stage tích lũy và chọn model theo48 câu validation tự sinh.
Đã nhận/verify user train đủ2.800 updates T4/FP16,0 skip, chọn step2.200.
[WP07.6.3 validation](docs/wp07_6_3_validation.md): additional copy32/32, single5/32,
multi0/32; pilot validation5/150 so với SFT500 cũ2/150. Arithmetic vẫn yếu;
chưa đo test của curriculum model hoặc fit threshold.
Curriculum có [bản Kaggle và hướng dẫn chạy nền](docs/wp07_curriculum_kaggle.md),
giữ cùng source/data/recipe với Colab.
Smoke WP02 chỉ dùng RNG/ma trận nhỏ; WP03 chưa đánh giá chất lượng model.

WP02 đã nghiệm thu CPU, RTX 4060 và Colab A100; xem [evidence](docs/wp02_validation.md).
Baseline được đánh dấu bằng tag `wp02-baseline`; WP03 phát triển trên branch riêng.
Scope WP03: [handoff](docs/wp03_handoff.md); cách chạy: [WP03 data pipeline](docs/wp03_data.md).
WP04: [tokenizer và API chung](docs/wp04_tokenizer.md), [nghiệm thu](docs/wp04_validation.md).
WP05 đang chia thành 5 phase: [kế hoạch kiến trúc](docs/wp05_architecture.md).
WP05.1 có model config, embedding, RoPE và RMSNorm; WP05.2 có causal MHA và padding masks.
WP05.3 có SwiGLU và pre-norm decoder block với residual connections.
WP05.4 có full decoder, LM head và causal CE loss; candidate tied có **46.148.096 tham số**.
[Báo cáo WP05.4](docs/wp05_4_validation.md).
**WP05 đã đạt gate kiến trúc**: overfit batch nhỏ và full-model causal/padding isolation,
xem [WP05.5](docs/wp05_5_validation.md). Kết quả này chưa đo khả năng tổng quát hóa.
WP06 chia thành 5 phase: [kế hoạch cache/inference](docs/wp06_inference.md).
WP06.1 có KV storage/transactions; WP06.2 đã tích hợp cached prefill/token/chunk forward.
[Báo cáo WP06.2](docs/wp06_2_validation.md). WP06.3 có greedy/temperature/top-k/top-p,
EOS và seeded uncached generation: [báo cáo](docs/wp06_3_validation.md).
WP06.4 đã đối chiếu cached/uncached logits và generated tokens:
[nghiệm thu](docs/wp06_4_validation.md). WP06.5 đã đo TTFT/next-token latency/tokens/s
và CUDA allocated/reserved/peak tại L128/512/1024/2048:
[kết quả](docs/wp06_5_validation.md), [protocol](docs/wp06_profiling.md).

Nguồn kế hoạch: [LLM From Scratch — Hướng C | Project HQ](https://app.notion.com/p/4093badafe55810db45bfcc26b766de9)
(bản cập nhật 31/10/2026; hạn đồ án 01/12/2026).

## Hai giai đoạn

WP08 triển khai theo [bốn phase](docs/wp08_sample_bank.md): WP08.1 dựng ordered
sample bank, điểm log-prob từ model và tách gold; WP08.3 đã có offline replay.
Smoke ngắn: `uv run --no-sync python -u scripts/check_sample_bank.py`.
[WP08.1 đã qua nghiệm thu kỹ thuật](docs/wp08_1_validation.md): 879 tests,
hai bank lặp exact trên CPU và selected2200/RTX4060.
[WP08.2 đã thu đủ2.880 ứng viên](docs/wp08_2_validation.md), pilot30 câu/2 checkpoints/3 seeds/K16.
Selected2200 easy coverage@16 trung bình56,7%; medium/hard chưa có trace được verified.
[WP08.3 đã replay8 policy](docs/wp08_3_validation.md),1.440 quyết định và repeat exact;
majorityK16 chỉ đúng1/90 question-trials mỗi checkpoint.
[WP08 đã chốt về kỹ thuật](docs/wp08_4_validation.md): ưu tiên WP03 easy cho diagnostic,
giữ GSM8K làm supplementary stress (greedy probe SFT500:1/16, selected2200:0/16).
Gate năng lực để khẳng định lợi ích confidence stopping chưa đạt.
[Đã chuẩn bị một vòng easy SFT trước WP09](docs/easy_recovery.md): source selected2200,
budget1.000 updates, Colab luôn in log, selection/gate tách biệt. User chạy full training;
local smoke không phải kết quả cải thiện năng lực.
[Full Kaggle run đã được audit](docs/easy_recovery_completed.md): selected900,
gate development6/48→45/48; WP03 2/4, authored43/44. Chỉ3 câu sai nên bước tiếp theo
là khóa benchmark/split WP09.1 trước calibration, không train thêm vòng SFT.
[WP09.1 đã khóa benchmark diagnostic](docs/wp09_confidence.md): probe mới0/48,
200 câu chia fit60/threshold40/evaluation100; chưa đạt gate cho calibration/efficacy.
[WP09.2 pilot đã có bank tái sử dụng](docs/wp09_pilot.md):960 candidates,
oracle0/60 trials, greedy0/20;39/60 trials unanimous ởK16 nhưng sai.
Chưa fit calibrator hoặc mở evaluation.
[WP09.3 đã replay9 baseline](docs/wp09_baselines.md): cả9 accuracy0%; unanimous-min2
tiết kiệm74,64% prefix tokens nhưng42,64% khi tính đủ batch8, với51/60 lần dừng sớm sai.
Đây là diagnostic cost/false consensus, chưa phải efficacy hoặc online latency.
[WP09.4A đã phân tích confidence theo prefix](docs/wp09_confidence_diagnostics.md):
K16 agreement TB91,67%,39/60 unanimous nhưng sai; reliability chỉ là raw-score diagnostic.
Chưa có dữ liệu đúng/sai đủ để fit calibration/threshold.
[WP09.4B đã có calibration engine](docs/wp09_calibration.md): logistic NumPy,
artifact save/load, synthetic held-out Brier0,4357→0,2033. Đây là engineering verification;
pilot thật0 positive groups nên chưa fit model calibrator. WP09.5 có thể implement tiếp.
[WP09.5 đã implement threshold và CGES-style](docs/wp09_policies.md): synthetic selection/freeze
trước evaluation; real replay29 methods/1.700 decisions, accuracy đều0%. Real calibrated
policies chưa chạy; không chọn real threshold hoặc mở held-out model evaluation.
[WP09.6 đã tổng hợp/audit evidence](docs/wp09_review.md):72 source files,6 configs,
bảng29 methods, reliability và5 ca lỗi. Đóng engineering/diagnostic; real calibration,
threshold selection và held-out efficacy vẫn chưa nghiệm thu.
[WP10.1 đã có benchmark harness](docs/wp10_benchmark.md): `grast benchmark`,60 metric
cells theo K/difficulty/seed, JSON/CSV và registry cohort/fingerprints.29 policy rows
WP09 được nhập có provenance riêng; multi-checkpoint/temperature và online profiling chưa đo.
[WP10.2 đã có offline analysis](docs/wp10_offline_analysis.md): `grast analyze-bank`,
modal stability, error-pair diagnostics và paired K ablation. Pilot lặp cùng đáp án sai
87,46% slot pairs; binary-error phi undefined vì mọi mẫu sai. CP/temperature collection
plan đã khóa budget nhưng chưa thực hiện; bước tiếp theo WP10.3 online profiling.
[WP10.3 đã đo GPU thật](docs/wp10_online_profiling.md): selected900 trên RTX4060,
40 system +120 policy requests; exact bank-token equivalence. L2048 cached decode2,65×;
consensus mean latency saving38,74% so fixed-K16 trên subset4 câu,khác prefix proxy65,60%.
Không chấm accuracy/fit threshold; bước tiếp theo WP10.4 tổng hợp và error analysis.
[WP10.4 đã audit/tổng hợp](docs/wp10_review.md): một lệnh `grast review-evaluation`,
5 failure cases, bảng nghiệm thu và5 figures có thể tái tạo không cần model.
Đóng engineering/diagnostic trong pilot đã khóa; controlled CP/temperature collection
và real calibrated/held-out efficacy vẫn chưa hoàn tất. Không tự mở thêm lượt train.

1. **Đồ án:** *When Does Confidence-Gated Test-Time Scaling Fail? A Study of
   Reliability and Compute Efficiency in Small Language Models.* Nghiên cứu confidence
   theo độ khó/checkpoint, fixed-K và stopping, calibration, token cost và online KV profiling.
2. **NCKH, sau 01/12/2026:** *Learning Memory-Constrained Adaptive Test-Time Sampling
   Policies under Shared GPU Budgets.* Chỉ mở khi workload đồng thời thật sự tạo memory
   contention; RL không nằm trong critical path đồ án và chưa có implementation trong repo.

Feasibility reasoning cần được kiểm tra/cải thiện trên validation trước nghiên cứu confidence.
Candidate 46,15M đã overfit batch chẩn đoán; corpus training feasibility vẫn cần kiểm chứng.
Không dùng `AutoModelForCausalLM` làm kiến trúc chính.

## Bắt đầu

Bộ tài liệu WP11.1: [proposal và hướng dẫn dựng lại](reports/paper/README.md),
[outline báo cáo IEEE hai cột](reports/paper/outline.md),
[rubric chính thức và evidence](reports/paper/rubric.md),
[claim ledger](reports/paper/claims.md). Báo cáo đầy đủ được bổ sung ở WP11.2;
chưa tuyên bố calibrated/held-out efficacy từ pilot hiện tại.
WP11.2: [báo cáo IEEE 7 trang](output/pdf/grast_paper.pdf),
[source và lệnh dựng lại](reports/paper/README.md),
[review/rubric hiện tại](reports/paper/paper_review.md). Demo acceptance ở WP11.3.

Cài [uv](https://docs.astral.sh/uv/getting-started/installation/), rồi chạy trong repository:

```powershell
uv sync --locked --extra cpu --extra data
uv run --no-sync grast smoke --config configs/experiments/local_smoke.toml
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest
uv build
```

Chuẩn bị dữ liệu thật và fixed pilot:

```powershell
uv run --no-sync grast prepare-data --config configs/data/wp03.toml
# Các lần sau có thể thêm --offline để dùng lại cache đã xác minh.
uv run --no-sync grast train-tokenizer --config configs/tokenizer/train.toml
```

Python mặc định là 3.11 trong `.python-version`. `uv.lock` cố định dependency đã resolve.
Package phân phối tên `grast`, import bằng `llm_scratch`. Extra `cpu` cài PyTorch 2.9.1
CPU; dùng `uv sync --locked --extra cuda --extra data` cho CUDA 12.8, rồi chọn config `local_cuda.toml`.
Hai extra loại trừ nhau. Dùng `--no-sync` khi chạy để giữ đúng runtime đã chọn.
Colab dùng PyTorch có sẵn và ghi phiên bản thực tế, xem [WP02](docs/reproducibility.md).

## Cấu trúc

```text
.github/                 CI, Dependabot cho Actions, issue và PR templates
configs/                 data/source lock, model, tokenizer, pretrain, sft, sampling, experiments
src/llm_scratch/
  data/                  tokenizer, datasets, collator, difficulty
  model/                 config, layers, attention, transformer, cache
  training/              trainer, checkpoint, optim
  inference/             generate, sampling, profiling
  reasoning/             formatting, answer_extraction, voting, confidence, calibration, stopping
  research/              sample_bank, policy_replay, modal_analysis, error_analysis
  evaluation/            benchmarks, metrics, latency_vram
  utils/                 seed, logging
scripts/                 data/tokenizer tools, model/cache/generation diagnostic probes
tests/                   package, reproducibility, data/math, answer extraction, BPE và adapters
notebooks/               Colab preflight, pretraining/SFT/curriculum và easy recovery
experiments/             fixed diagnostic fixtures và validation manifests
artifacts/               runs, checkpoints, tokenizers, sample_bank, results (gitignore)
reports/                 figures, paper
docs/                    roadmap, data contracts, GitHub workflow
```

Xem [phạm vi và lộ trình](docs/roadmap.md), [data contracts](docs/data_contracts.md),
[GitHub workflow](docs/github_workflow.md), [WP02 reproducibility](docs/reproducibility.md)
và [hướng dẫn đóng góp](CONTRIBUTING.md).

## Quy tắc nghiên cứu

- Gold label chỉ dùng training/evaluation, không làm policy input.
- Calibration fit trên validation, báo cáo trên held-out test.
- Phân biệt pass@K/coverage@K với majority-vote accuracy.
- Replay offline không được trình bày là latency/VRAM thực đo.
- Không đánh dấu Done khi thiếu bằng chứng acceptance; không xem scaffold là kết quả nghiên cứu.
