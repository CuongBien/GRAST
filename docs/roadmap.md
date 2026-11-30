# Phạm vi và lộ trình

Nguồn: [Project HQ](https://app.notion.com/p/4093badafe55810db45bfcc26b766de9),
research focus cập nhật 31/10/2026. Tài liệu này ánh xạ kế hoạch vào repository;
không thay đổi ngày hoặc trạng thái task trong Notion.

## WP01 — repository skeleton

- Dựng package `src/llm_scratch` và module placeholders theo HQ.
- Có pyproject, lockfile, Python pin, lint/format, smoke tests, build và CI.
- Có quy trình GitHub branch/PR/issue và hướng dẫn settings.
- Có thư mục configs, scripts, Colab scaffold, artifacts, experiments, reports.
- Ghi data contract và ranh giới hai giai đoạn.

## WP02 — configuration và reproducibility

Config model/tokenizer/training/generation/experiment, seed Python/NumPy/PyTorch,
metadata Git/config/seed/runtime, log, run directories và checkpoint RNG.
Smoke so sánh hai tiến trình mới và tiếp tục RNG từ checkpoint, không chạy model/training.
Các default trong config là draft/debug, không phải kết luận về feasibility hay hyperparameter.
Xem [WP02](reproducibility.md) để biết cách chạy và giới hạn nghiệm thu.
Các mục tiêu model/nghiên cứu bên dưới vẫn là công việc tương lai.

WP02 đã đạt nghiệm thu local và Colab A100 ngày 05/11/2026.
Evidence được kiểm tra với source fingerprint và lưu manifest trong repository;
tag `wp02-baseline` chốt WP01+WP02 trước các thay đổi WP03.

## WP03 — Dataset & Benchmark Design (đã triển khai)

Scope chốt ngày 05/11/2026: ưu tiên TinyStories cho pretraining ban đầu; bộ toán có độ khó
điều chỉnh; answer normalization; train/validation/test và dedup; GSM8K bổ sung;
pilot cố định. Nghiệm thu cần manifest, script tạo/tải dữ liệu, answer-extraction tests
và fixed pilot. Không dùng test set chọn threshold.
Đã có pipeline nguồn thật, numeric-v1, split/dedup và fixed pilot 300 câu.
Xem [WP03 data](wp03_data.md) và [validation](wp03_validation.md) để tái lập/kiểm tra.

## WP04 — Tokenizer from Scratch (đã triển khai)

Byte BPE tự viết, Unicode lossless, tám control tokens, vocab/merges/config/checksum,
API chung cho pretraining/SFT/inference và thống kê trên dữ liệu WP03.
Chỉ fit TinyStories train; held-out dùng kiểm tra codec cố định.
Xem [thiết kế và cách chạy](wp04_tokenizer.md), [nghiệm thu](wp04_validation.md).

## WP05 — Transformer Architecture (đã đạt nghiệm thu kiến trúc)

WP05.1 config/embedding/RoPE/RMSNorm → WP05.2 causal MHA/masks →
WP05.3 SwiGLU/decoder block → WP05.4 decoder/LM head/loss/parameter count →
WP05.5 overfit và causal-isolation của model hoàn chỉnh.
Mỗi phase có test/báo cáo/commit riêng; chỉ chốt WP05 sau gate cuối.
Xem [kế hoạch và contract](wp05_architecture.md), [kết quả phase 1](wp05_1_validation.md)
và [kết quả phase 2](wp05_2_validation.md), [phase 3](wp05_3_validation.md), [phase 4](wp05_4_validation.md),
[phase 5 / gate cuối](wp05_5_validation.md). Đã overfit fixture cố định, kiểm tra loss,
gradients, causal/padding isolation và checkpoint continuation; chưa pretrain corpus.

## WP06 — KV Cache & Autoregressive Inference (đã đạt nghiệm thu)

WP06.1 cache storage/transactions → WP06.2 prefill/token decode/RoPE/masks →
WP06.3 greedy/temperature/top-k/top-p/EOS → WP06.4 cached/uncached equivalence →
WP06.5 online profiling TTFT/latency/throughput/VRAM tại L=128/512/1024/2048.
Từng phase có báo cáo/commit riêng; đã có equivalence và profiling online thực đo.
Xem [kế hoạch và contracts](wp06_inference.md), [phase 1](wp06_1_validation.md),
[phase 2](wp06_2_validation.md), [phase 3](wp06_3_validation.md),
[phase 4](wp06_4_validation.md). Đã có cached/uncached generation với greedy/temperature/
top-k/top-p/EOS, logits/tokens equivalence và RoPE/context guards.
[WP06.5](wp06_5_validation.md) lưu raw timing/VRAM và protocol RTX 4060 Laptop,
B1/N16/FP32, L128/512/1024/2048, explicit inference context 2064; baseline 1024 giữ nguyên.

## WP07 — Pretraining & CoT SFT (theo phase)

WP07.1 training engine/optimizer/scheduler/AMP/accumulation/log → WP07.2 data và full
corpus resume → WP07.3 pretraining Colab → WP07.4 CoT formatting/SFT Colab → WP07.5
checkpoint capability/curves/pilot. Theo yêu cầu 17/11/2026, agent verify chạy ngắn;
user chạy train dài trên Colab, mọi runner luôn in progress logs. Không đóng WP07
khi chỉ có fixed-fixture smoke hoặc chưa có artifacts từ corpus training.
Xem [contracts/phases](wp07_training.md), [nghiệm thu WP07.1](wp07_1_validation.md).
WP07.2 đã có [pretraining data + consumed-cursor resume](wp07_data.md),
[evidence](wp07_2_validation.md); mới verify vài updates, chưa phải corpus baseline.
WP07.3 có [runner/config/Colab](wp07_pretraining.md), checkpoints định kỳ và curves;
đã nhận/verify corpus checkpoint2.000updates T4 ngày20/11/2026, val loss1,56740.
WP07.4 đã nhận/verify SFT500updates T4, target val loss0,54306.
WP07.5 đã có [checkpoint/text/full pilot](wp07_5_validation.md): SFT val2/150,
test1/150, format test100%. Artifacts kỹ thuật đủ; reasoning feasibility chưa thiết lập.
Không fit threshold hoặc chọn recipe dựa vào test vừa đo.
WP07.6.1 đã [đo copy/arithmetic và coverage@16](wp07_6_1_validation.md): diagnostic
train64/64, authored validation copy1/8 và arithmetic0/8; SFT gốc covered5/30 câu
validation nhưng chỉ5/480 candidates đúng, cả năm có trace sai. Bước tiếp theo là
WP07.6.2 curriculum/data coverage với generated validation EM.
WP07.6.2 đã có [data/runner/Colab](wp07_curriculum.md), recipe400/1.200/1.200 updates,
fixed generated-validation48 và selected inference export.
Ngày25/11 user đã train đủ2.800 updates,0 skip; [WP07.6.3](wp07_6_3_validation.md)
đã verify selected2200 và đo validation: copy32/32, single5/32, multi0/32; pilot5/150.
Arithmetic feasibility còn yếu. Chưa đo sample bankK16 của model mới hoặc fit confidence.

## WP08 — Feasibility Test & Sample Bank (theo phase)

[WP08.1](wp08_sample_bank.md) dựng bank có checksum, thứ tự ứng viên/seed/checkpoint,
raw-model log-probability và tách gold khỏi policy observations. Đã đạt
[smoke kỹ thuật CPU/checkpoint thật](wp08_1_validation.md); chưa chạy full pilot.
WP08.2 đã [khóa30 câu và thu đủ2.880 ứng viên](wp08_2_validation.md),2 checkpoints/3 seeds/K16.
Selected2200 easy coverage56,7%; medium/hard chưa có trace được verified.
WP08.3 đã [replay8 policy trên cùng prefix](wp08_3_validation.md),1.440 quyết định,
repeat exact; majorityK16 đúng1/90 mỗi checkpoint.
WP08.4 đã [chốt review và benchmark](wp08_4_validation.md): engineering gate đạt;
ưu tiên WP03 easy diagnostic, GSM8K supplementary stress; capability/efficacy gate chưa đạt.
Không fit stopping/calibration trên test và không gọi replay cost là online latency.

Trước WP09, đã chuẩn bị [một vòng easy SFT có budget cố định](easy_recovery.md),
khởi tạo từ selected2200. Agent verify ngắn; user chạy1.000 updates trên Colab.
Selection16 và gate48 tách theo cặp toán hạng, không mở test. Chỉ kết luận sau full run;
không tự thêm vòng train nếu gate yếu. Sau đó chuyển WP09 theo phạm vi evidence cho phép.

Ngày28/11 đã [audit full easy recovery](easy_recovery_completed.md):1.000 updates,
selected900, gate6/48→45/48 (WP03 2/4, authored43/44). Capability screen đạt;
chỉ3 negatives nên cần thiết kế benchmark/split trước calibration trong WP09.1,
không mở thêm vòng SFT và không gọi đây là test accuracy.

## WP09 — Confidence-Gated Sampling

[Kế hoạch6 phase và protocol](wp09_confidence.md). WP09.1 đã khóa design probe48
và main benchmark200 câu với fact groups không trùng. Probe mới0/48, control cũ6/8
khớp inference trước đó: trạng thái diagnostic_only. WP09.2 chỉ generate/chấm20 câu
calibration_fit trong main; threshold40/evaluation100 vẫn chưa mở.

[Pilot WP09.2 đã hoàn tất](wp09_pilot.md):20 câu,3 seeds,K16;0/960 candidates đúng,
prefix winner không có positive, greedy0/20. Bank lưu đầy đủ token/logprob/order và
có thể replay offline. Screen không đạt; không mở full bank, không fit calibrator,
không chấm threshold/evaluation.
[WP09.3 đã replay9 baseline](wp09_baselines.md),480 sampled+20 greedy decisions,
repeat exact từ wheel. Tất cả accuracy0%; unanimous-min2 dừng sai51/60 và tiết kiệm
42,64% batch tokens so K16 (74,64% prefix proxy). Calibration/threshold efficacy
vẫn no-go; không gọi replay cost là online latency.
[WP09.4A đã có prefix confidence/reliability diagnostics](wp09_confidence_diagnostics.md):
960 prefixes, accuracy0%; K16 mean agreement0,9167, entropy chuẩn hóa0,0716.
Raw ECE/Brier chỉ mô tả; AUROC undefined vì một lớp, không fit calibrator.
[WP09.4B đã implement và verify trên synthetic](wp09_calibration.md), artifact nạp lại
exact và ranh giới fit/assessment được kiểm thử. Pilot thật0 positive/20 negative groups
nên không fit calibrator thật.
[WP09.5 đã implement/verify policies](wp09_policies.md): synthetic selection và reload
trước evaluation, real29 methods/1.700 decisions đều accuracy0%. Bước kế tiếp WP09.6
tổng hợp evidence và failure analysis.
[WP09.6 đã audit/tổng hợp](wp09_review.md): engineering/diagnostic hoàn tất,
72 source files/6 configs được xác minh; real-calibration/held-out efficacy chưa đạt.
Đầu ra sẵn cho Results/Limitations và demo, không tuyên bố WP09 scientific acceptance đầy đủ.

## WP10 — Evaluation, Profiling & Error Analysis

Chia4 phase: benchmark harness → offline analysis/ablation → online profiling →
error analysis và nghiệm thu. [WP10.1 đã triển khai](wp10_benchmark.md): một lệnh
benchmark frozen bank, accuracy/coverage@K/plurality và raw calibration metrics,
registry cohort/factors, JSON/CSV/figures có seed/config. Current bank một checkpoint,
T0,8; multi-checkpoint/temperature chưa thu, latency/VRAM để null.
[WP10.2 đã phân tích offline](wp10_offline_analysis.md):15 modal cells,405 error-pair
rows và21 paired K contrasts.87,46% slot pairs cùng wrong answer; phi undefined do
constant errors. Đã khóa CP/temperature collection plan, chưa thu mẫu mới. Tiếp theo
WP10.3 đo online latency/VRAM riêng; WP10.4 tổng hợp error analysis/nghiệm thu.
[WP10.3 đã hoàn tất profiling thực đo](wp10_online_profiling.md):40 system và120 policy
requests,selected900/RTX4060/FP32. Batch overshoot được charge; measured latency savings
khác prefix proxies. Source-bank token IDs khớp exact; không đọc references/chấm accuracy.
Tiếp theo WP10.4 tổng hợp kết quả,ít nhất5 failure cases và giới hạn scientific acceptance.
[WP10.4 đã chốt review](wp10_review.md):23 source files được audit,5 distinct failure
cases và bảng nghiệm thu có scope. Engineering/diagnostic hoàn tất; full scientific
efficacy còn partial do chưa thu controlled checkpoint/temperature hoặc có real
calibrator/held-out evaluation. Bước bàn giao là báo cáo/demo với các giới hạn này.

## Giai đoạn 1 — đồ án, hạn 01/12/2026

*When Does Confidence-Gated Test-Time Scaling Fail? A Study of Reliability and
Compute Efficiency in Small Language Models.* Không tuyên bố confidence stopping là thuật toán mới.

| Mốc HQ | Công việc và gate dự kiến |
| --- | --- |
| W1: 30/10–05/11 | Proposal 2 trang, thiết kế, tokenizer, unit tests khởi tạo |
| W2: 06/11–12/11 | Decoder, pretrain baseline, generation, cached/uncached logits, profiling L=128/512/1024/2048 |
| W3: 13/11–19/11 | CoT SFT, feasibility gate, sample bank K=16, majority, confidence baseline |
| W4: 20/11–26/11 | Offline replay, calibration, modal saturation, accuracy–cost, ít nhất 5 ca lỗi, paper/demo |
| Buffer: 27/11–30/11 | Chạy lại, sửa lỗi, kiểm tra nộp |

Critical path: tokenizer → decoder/causal masking → pretraining → checkpoint → CoT SFT
→ K candidates → answer extraction → benchmark → paper/demo.

Baseline tối thiểu: greedy, fixed-K majority, consensus early stop, confidence threshold.
CGES-style nếu đủ thời gian. K dự kiến: 1, 2, 4, 8, 16. Benchmark toán phân mức khó
là chính; GSM8K có thể chỉ là stress test.

Metrics dự kiến: accuracy, pass@K/coverage@K, majority accuracy, ECE, Brier,
premature-stop, generated tokens và online latency/VRAM. Chỉ fit calibration trên validation.

Go/no-go: model giải được tỷ lệ bài toán đủ phân tích và có confidence signal đúng/sai
để kiểm định. Không mặc định model nhỏ đạt accuracy cao trên GSM8K.

## Giai đoạn 2 — NCKH, sau 01/12/2026

*Learning Memory-Constrained Adaptive Test-Time Sampling Policies under Shared GPU Budgets.*

Chỉ khởi động memory RL khi đo online xác nhận nhiều query thật sự tranh chấp VRAM.
Sau đó mới xét controller, action masking/admission control và baseline supervised/heuristic.
Không có RL/controller implementation hoặc dependency trong bước 1.

## Các quyết định còn mở

Kích thước/context model, GPU budget và threshold/calibration cần kiểm chứng
ở task tương ứng. Các config draft/debug của WP02 chỉ cung cấp contract và default ban đầu.
