# WP10.4 — final evaluation review

Ngày30/11/2026 đã có một lệnh audit/tổng hợp WP10.1–3 và xuất report,CSV,PNG/SVG,
reliability diagram và5 failure cases cố định. **Đóng phần engineering/diagnostic của
WP10 trong phạm vi pilot đã khóa; scientific acceptance vẫn partial.** Không sinh mẫu,
train,fit calibration,chọn threshold hoặc mở held-out trong phase này.

## Chạy lại

```powershell
uv run --no-sync grast review-evaluation --config configs/evaluation/wp10_review.json
```

Lệnh dùng frozen bank và measurements đã có,không cần weights/GPU. Luôn in bắt đầu,
hoàn tất audit offline,online/error cases và run directory. Mỗi run lưu config snapshot,
Git/runtime,source checksums và protocol. Protocol đã commit `9d463c1` trước phân tích;
Primary run từ implementation `6c03aed`,Git clean.

Từ report ZIP đã giải nén,có thể chỉ vẽ lại mà không chạy model:

```powershell
uv run --no-sync python -m llm_scratch.evaluation.review `
  --report report/report.json --output-root figures-new
```

Output folder phải mới. Gói ZIP còn có frozen evidence để chạy lại full audit bằng
config portable; không bao gồm checkpoint weights. Raw banks/tokens chỉ lưu local.
Các5 curated excerpts trong error report là dẫn chứng đã chọn,không phải public raw bank.

## Đã kiểm chứng

- WP10.1: tính lại60 bank metric cells,600 reliability bins và đối chiếu29 historical
  audited policy rows. Đây là imported evidence,không phải29 replay mới.
- WP10.2: tính lại15 modal cells,405 error-pair rows và21 paired K ablations từ bank.
- WP10.3: tính lại quantiles từ clock/timing samples; kiểm monotonic token timestamps,
  generated-token vs padding/overshoot accounting,CUDA allocator peaks,shared tokens,
  repeat decisions và archived stopping history.96 sampled timing requests khớp bank;
  đây là kiểm chứng offline,không phải chạy lại GPU.
- 24 source files được kiểm SHA trước/sau audit; checkpoint provenance nhập từ source
  bank và original online run đã checksum/Git-clean verify,không nạp/check lại weights.
- Gold chỉ từ20 calibration_fit questions. Reserved threshold/evaluation/test không đọc.
  Policy decision audit nhận immutable prefix; không có references trong policy inputs.

## Kết quả chính

| Phần | Kết quả và phạm vi |
| --- | --- |
| Offline pilot |20 questions ×3 seeds ×16 =960 stored candidates |
| Candidate / coverage / plurality accuracy |0% tại mọi K1/2/4/8/16 |
| Raw agreement K16 |0.9167; ECE0.9167,Brier0.8625; chưa calibrated |
| Wrong-answer repetition |87.46% candidate-slot pairs cùng canonical wrong answer |
| Binary error correlation |Phi undefined vì mọi indicator đều sai; không tự điền1 |
| Paired K1→16 |Thêm364.95 prefix tokens/trial,accuracy/coverage không tăng |
| Online system |40 measured requests,L128/512/1024/2048,cached/uncached |
| Online policy |120 measured requests,subset4 questions ×2 seeds ×3 repeats ×5 methods |
| L2048 cached decode |2.65× uncached trên RTX4060/FP32;không ngoại suy hardware khác |
| Consensus vs fixed-K16 trên subsetonline |Prefix saving65.60%,physical-token saving37.52%,mean latency saving38.74% |

Accuracy-token table dùng full20 offline;online latency/VRAM dùng subset4 riêng. Không
nối hai scopes thành bảng accuracy-latency hoặc coi120 timing repeats là120 bài độc lập.
Dedicated greedy khác sampled first answer. Không dùng offline elapsed time làm inference latency.

## Năm failure cases

Selection rule đã khóa: minimum trial seed42,K16,wrong nonabstaining plurality;
hash question IDs trong từng difficulty rồi round-robin5 distinct questions. Đây là
post-hoc illustrative examples,không là5 causal failure categories hoặc prevalence estimate.

| Case | Định nghĩa R1 trong đề | Gold | Plurality | Agreement | Representative trace |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | the difference of 112 and 30. | 82 | -18 | 100.00% | R1 = 12 - 30 = -18. |
| 2 | the sum of 27 and 65. | 92 | 122 | 87.50% | R1 = 27 + 65 = 122. |
| 3 | the difference of 109 and 53. | 56 | 26 | 100.00% | R1 = 109 - 53 = 26. |
| 4 | the difference of 16 and 55. | -39 | 11 | 93.75% | R1 = 16 - 55 = 11. |
| 5 | the difference of 105 and 13. | 92 | 12 | 81.25% | R1 = 105 - 13 = 12. |

Cả5 representative completions đều format-valid và không prefix candidate nào đúng.
Case1 viết lại112 thành12: phép12−30=−18 đúng theo hai literal trong trace,nhưng không
trả lời phép112−30 của đề. Đây là observed operand mismatch; không xác định cơ chế gây ra.
Case2–5 có phép tính sai ngay trong trace,được kiểm bằng Fraction chính xác:
27+65=92;109−53=56;16−55=−39;105−13=92.

Literal parser chỉ đọc mẫu `Rn = a op b = c`,không eval model text. Trace không parse
được giữ unverified; arithmetic đúng cục bộ không chứng minh reasoning faithful hoặc
final answer đúng. Chưa có causal intervention để kết luận model memorization/carry
mechanism/attention failure. Curated cases có full question,seed,candidate index,token
hash,trace và gold trong `experiments/wp10_4_error_cases_20261130.json`.

## Bảng nghiệm thu và phần còn thiếu

| Hạng mục | Trạng thái |
| --- | --- |
| Script benchmark/audit tự động,seed/config/provenance |Đạt engineering |
| Accuracy,coverage,majority,raw ECE/Brier và reliability diagram |Đạt descriptive pilot scope |
| Difficulty/K/seed và paired K ablation |Đạt trên bank hiện tại |
| Modal stability và wrong-answer concentration |Đạt finite-bank diagnostics |
| Nondegenerate error correlation |Không xác định với all-wrong pilot |
| Online latency/VRAM riêng offline |Đạt local measured profiling |
| Ít nhất5 failure cases |Đạt,có literal checks và evidence |
| Multi-checkpoint/temperature controlled study |Chưa thu;plan WP10.2 chưa launch |
| Real calibration/threshold và held-out efficacy |Chưa chứng minh;không fit/chấm thêm |
| A100/optimized serving/concurrent-memory scaling |Không được đo/không tuyên bố |

**Kết luận được hỗ trợ:** Trong pilot của checkpoint46M này,agreement rất cao vẫn
đi cùng đáp án sai;thêm samples không cải thiện coverage. Batch-aware online cost giảm
ít hơn prefix-token proxy gợi ý. Đây là diagnostic result để viết Results/Limitations
và demo,không chứng minh confidence-gated sampling thất bại trên mọi model/benchmark.

Plan thu thêm2 checkpoint ×3 temperature đã khóa nhưng chưa được thực hiện. Không tự
mở training hoặc thu bank để biến trạng thái partial thành pass. Nếu cần scientific
acceptance đầy đủ,cần controlled data collection và một protocol hợp lệ cho real
calibration/threshold/held-out evaluation; không dùng test để chọn threshold.

## Đầu ra

`<run>/artifacts/review/` có `report.md`, `report.json`, `input_manifest.json`,
`acceptance.csv`, `accuracy_token_tradeoff.csv`, `bank_metrics.csv`,
`reliability_bins.csv`, `k_ablations.csv`, `online_timing_audit.jsonl`,
`failure_cases.json` và5 figures PNG/SVG. Full report chứa historical online measurements,
không tạo online latency mới trong lúc audit. Artifact/scorer data không đi vào policy.

Receipt: `experiments/wp10_4_validation_20261130.json`.
Full local suite cuối cùng:1.034 tests qua trong327.63 giây tại `adb9076`; audit/portable
suite7 tests cũng qua. Wheel và ZIP giải nén cho10 file report/data và5 PNG khớp từng byte
khi cấm load/forward,fit,threshold selection và tạo replay mới. Source catalog gồm
protocol nền để full audit chạy độc lập; raw reliability diagram đã kiểm tra trực quan.
Sau WP10.4,có thể chuyển sang biên soạn báo cáo/demo bằng evidence đã khóa và ghi đúng
các giới hạn trên; chưa có nghiệm thu full scientific efficacy để tuyên bố.
