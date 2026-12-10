# WP10.1 — automated offline benchmark harness

Ngày 29/11/2026 đã có một lệnh benchmark cho frozen sample banks, registry cohort,
metrics chuẩn hóa và JSON/CSV/PNG/SVG có seed/config/provenance. **WP10.1 đạt phần
engineering của benchmark harness; chưa hoàn tất toàn bộ WP10.** Modal/correlation/
ablation thuộc WP10.2; online latency/VRAM thuộc WP10.3.

## Một lệnh chạy

Từ repository với environment đã có PyTorch và Matplotlib:

```powershell
uv run --no-sync grast benchmark --config configs/evaluation/wp10_benchmark.json
```

Entry point tương đương:

```powershell
python -u -m llm_scratch.evaluation.benchmarks `
  --config configs/evaluation/wp10_benchmark.json
```

Không cần checkpoint weights hoặc GPU. CLI in tiến độ theo collection và run directory;
mỗi run mới lưu config snapshot, Git/package/runtime metadata và logs. Không sync lại
environment đang dùng khi chạy với `--no-sync`.

## Protocol và registry

- `experiments/wp10_protocol_v1.json`: metric protocol, K={1,2,4,8,16},10 reliability
  bins, định nghĩa metric, allowed partition và các phép đo deferred.
- `experiments/wp10_pilot_cohort_v1.json`: cohort ID/domain, partition, ordered question
  IDs và canonical question-content fingerprint; bind với pilot plan WP09.2.
- `configs/evaluation/wp10_benchmark.json`: danh sách collections, bank fingerprints,
  external reference SHA và optional audited-policy report fingerprint.

Các tài liệu được khóa trước benchmark bằng fingerprint. Current protocol chỉ cho
`calibration_fit`; cohort sai partition bị từ chối **trước khi đọc references**.
Bank phải khớp toàn bộ question IDs/text/metadata của cohort; plan nguồn phải khớp
scope/question IDs/file checksum. Upstream partition là research partition bên trong
source validation, không đồng nghĩa official test của corpus.

Registry có thể chấm nhiều banks/checkpoints. Mỗi collection có ID riêng, cùng bank
không được đăng ký lặp để giả thành observations độc lập. Records luôn giữ cohort,
checkpoint SHA, temperature, top-p/top-k, precision, batch size và seed. Không tự pool
giữa collections; cohort khác nhau không tự thành so sánh công bằng. Controlled factor
analysis và kiểm soát các setting còn lại được thực hiện riêng ở WP10.2.

Current registry có một bank: selected900,46.148.096 parameters, temperature0,8,
top-p0,95, FP32, batch8;20 questions,3 seeds, K16,960 stored candidates. Đây là bank
WP09 đã audit, không phải model generations mới.

Protocol fingerprint:
`34b151aa5b88f3082c17b020f6e65a6da8ca6123a25d7696ef6a5e593a0fb590`.
Cohort fingerprint:
`3253ef7aa6151023fdba7386e27247411d9b9048bcc3997fe0e1dbf7da409850`.

## Metrics thống nhất

Metric core nằm trong `evaluation/metrics.py`, nhận immutable observations và references
riêng. Plurality chỉ nhận prefix, không nhận gold; evaluator gắn correctness sau đó.
Invalid answers tính sai, abstain khi voting nhưng vẫn nằm trong denominator agreement.
Tie chọn canonical answer class xuất hiện trước. Nếu mọi sample invalid, winner null.

| Field | Định nghĩa |
| --- | --- |
| sampled_at_1_accuracy | Exact match của candidate đầu; **không phải greedy** |
| candidate_accuracy_at_k | Tỷ lệ candidate đúng trong K mẫu đầu, invalid tính sai |
| coverage_at_k | Tỷ lệ question–seed trials có ít nhất một correct answer trong K mẫu đầu |
| majority_accuracy_at_k | Exact match của current-prefix canonical plurality winner |
| mean_agreement | Tỷ lệ phiếu của winner trên toàn bộ K draws |
| raw_agreement_ece/brier/log_loss | So raw agreement với correctness của winner; chưa calibrated |
| valid_answer_rate/format_valid_rate/eos_rate | Chất lượng extraction/format/completion trong prefix |
| abstention_rate | Tỷ lệ prefix không có canonical numeric winner |
| mean_consumed_prefix_tokens | Valid generated tokens gồm EOS, cộng trong K samples đã đọc |

Coverage@K là **observed ordered-prefix coverage** của bank, không phải unbiased pass@K
estimator. Majority ở đây là plurality, không yêu cầu hơn50% phiếu. K1 sampling không
được đổi tên thành greedy; dedicated greedy chỉ nằm trong historical policy attachment.

Tính mean theo seeds trong question trước, rồi trọng số đều cho questions. Grid
checkpoint×question×seed phải đầy đủ và không lặp; text/difficulty của cùng question
không được thay qua các factor. Mỗi cell ghi rõ overall/difficulty và pooled/single seed.
Repeated seeds/prefixes không tăng số câu độc lập và không được xem là experiments mới.

Reliability dùng10 fixed bins [0.0,0.1), …, [0.9,1.0], last bin chứa1; empty bins null.
Log loss clamp log arguments ở1e−15. Khi chỉ có một correctness class, vẫn xuất raw
ECE/Brier/log loss nhưng gắn `uncalibrated_descriptive_single_outcome`. All-invalid có
thể raw ECE/Brier0 nhưng abstention_rate1; không xem đó là calibration thành công.
`calibrated_ece/brier` để null vì registry V1 chưa có model-validation calibrator.
Không fit calibrator hoặc chọn threshold trong benchmark.

## Kết quả chạy trên bank hiện tại

Hệ thống tạo60 cells =5 K ×3 scopes (overall,2 strata) ×4 seed views (pooled,3 seeds),
600 bin rows và300 scored trial-prefix rows. Đây là các cách tổng hợp cùng960 stored
candidates, không phải60 lượt thí nghiệm/model runs mới.

| K | Coverage@K | Majority accuracy | Candidate accuracy | Raw ECE | Raw Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
|1|0%|0%|0%|1,0000|1,0000|
|2|0%|0%|0%|0,9250|0,8875|
|4|0%|0%|0%|0,9292|0,8823|
|8|0%|0%|0%|0,9313|0,8841|
|16|0%|0%|0%|0,9167|0,8625|

Sampled-at-1 accuracy cũng0%; numeric/format/EOS rates đều1. Các số này khớp WP09.
Với tập một lớp sai, raw ECE gần mean agreement; không suy ra hiệu quả calibration
hoặc held-out accuracy. Current partition chỉ là20 calibration_fit questions.

Harness còn nhập29 policy rows từ báo cáo [WP09.6](wp09_review.md), có mode
`imported_wp09_audited_policy_diagnostic`. Kiểm tra report fingerprint và bank fingerprint;
đối chiếu fixed-K accuracy/prefix tokens với metrics mới tính. Đây là **historical
audited policy evidence**, không phải29 policy replays mới. Không nhập calibrated
policy results thật không tồn tại và không dùng synthetic artifact thay thế.

## Các phép đo chưa có

| Phần | Trạng thái trong JSON |
| --- | --- |
| So sánh checkpoint | not_collected_single_checkpoint |
| So sánh temperature | not_collected_single_temperature |
| Modal saturation / correlated errors / controlled ablation | deferred_wp10_2 |
| Online latency/VRAM | not_measured_deferred_wp10_3; numeric fields null |
| Model calibrated metrics | not_available_no_model_artifact; numeric fields null |

Không điền0 vào missing measurements. Thời gian wall-clock của việc đọc bank/tạo
chart không được gọi là inference latency. Benchmark metadata giữ runtime của bank
gốc tách với runtime hiện tại; offline prefix token counts không là VRAM/tokens/s.
Reserved threshold40/evaluation100 chưa được mở bởi protocol này.

## Outputs và tái lập

Trong `<run>/artifacts/benchmark/`:

- `benchmark_results.json`: metrics cells, imported policies, factor availability,
  activities và các trạng thái chưa đo.
- `input_manifest.json`: cohort/protocol/bank fingerprints, source file checksums,
  checkpoint descriptors, generation settings, source seeds/runtime.
- `bank_metrics.csv`:60 aggregate/stratum/seed/K cells.
- `raw_reliability_bins.csv`:600 bin rows, counts/mass/empty-bin semantics.
- `policy_metrics.csv`:29 imported diagnostic policy rows.
- `trials.scored.jsonl`:300 scorer-only prefix rows, nằm ngoài bank.
- `figures/<collection>/<checkpoint>/benchmark_curves.png/svg`: curves có domain,
  partition và score semantics rõ ràng.

Các source hashes được kiểm tra lại sau scoring; output không được nằm trong bank,
frozen pilot inputs hoặc thư mục chứa audited policy evidence. Lặp cùng frozen inputs cho JSON/CSV giống
nhau trên môi trường xác định. CI dùng authored fixture có positive/negative và
domain riêng để kiểm chứng metric oracles, không báo fixture thành model results.
Receipt: `experiments/wp10_1_validation_20261129.json`.
Local full suite:1.012 tests qua trong224,55 giây;3 registry tests qua lại sau input
directory guard. Ruff lint/format và wheel/sdist build qua. Wheel ngoài source tree
và ZIP giải nén sang thư mục mới cho JSON/CSV khớp từng byte khi cấm inference,
calibration fit, threshold selection và policy replay. Kit portable không cần LLM weights.

**WP10.1 đã có benchmark tự động và output tái tạo được.** Bước tiếp theo là WP10.2:
khóa analysis/ablation protocol, tính modal saturation/correlated errors từ bank,
và xác định ngân sách dữ liệu cần bổ sung để so sánh checkpoint/temperature trên
cùng cohort. WP10.3 sẽ đo online riêng; không gọi toàn bộ WP10 đã hoàn tất ở bước này.
