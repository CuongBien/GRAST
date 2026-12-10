# WP10.3 — online evaluation profiling

Ngày 30/11/2026 đã đo online trên NVIDIA GeForce RTX4060 Laptop GPU8GB,
checkpoint easy-recovery selected900,46.148.096 parameters,FP32. Primary run bắt đầu
29/11 lúc23:54 và kết thúc30/11 lúc00:02 (Asia/Bangkok), từ commit sạch `1437772`.
Đây là lượt GPU chính thức đầu tiên theo protocol đã khóa; giữ mọi measured repeat.
Không train, fit calibrator, chọn threshold hoặc chấm gold/held-out accuracy.

## Chạy và tái tạo biểu đồ

```powershell
uv run --no-sync grast profile-online --config configs/evaluation/wp10_online.json
```

Lệnh default yêu cầu CUDA, không tự fallback CPU. CLI luôn in bắt đầu/hoàn thành từng
system condition và policy request, gồm cả warmup. Lưu config,Git/runtime,source SHA,
checkpoint SHA và raw measurements trong run directory. Checkpoint và bank giữ local.

Có thể vẽ lại từ report đã commit mà không chạy model/GPU; output phải là folder mới:

```powershell
uv run --no-sync python -m llm_scratch.evaluation.online_profiling `
  --report experiments/wp10_3_online_measurements_20261130.json `
  --output-root artifacts/wp10-3/replot-new
```

Đo lại timing cần checkpoint thật,source bank và CUDA; giá trị timing có noise,
không hứa bitwise-identical. Tái tạo biểu đồ/tính quantiles từ measurements cũ là tác vụ
riêng, không được báo thành lượt profiling mới.

## Protocol và hai workloads

`experiments/wp10_online_protocol_v1.json` đã commit `49d52b7` trước đo:

1. **System matrix:** L128/512/1024/2048,cached/uncached,B1,N16 greedy,EOS disabled;
   mỗi condition2 warmup +5 measured repeats.40 measured requests,640 token-ready
   timestamps,600 next-token intervals. Prompt synthetic all-valid IDs,không phải bài toán.
2. **Policy workload:**4 câu calibration_fit chọn cố định bằng hash của question ID,
   hai câu mỗi source difficulty,không dùng outcomes;seeds42/43. Mỗi question–seed có
   1 warmup +3 measured repeats cho dedicated greedy và4 sampled policies.
   **120 measured requests +40 warmup requests**;24 measured requests mỗi method.
   Cyclic method order thay theo case/repeat; không chạy test GPU đồng thời.

System dùng context-only model copy2064=2048+16,kiểm weights equal trước device transfer.
Source checkpoint và policy model vẫn context1024,RoPE theta/weights/architecture giữ nguyên.
Đây không là tuyên bố long-context quality. Backend PyTorch explicit MHA,không compile,
không thay kernel attention. PyTorch2.9.1+cu128,CUDA12.8,deterministic,TF32 off,CPU threads1.

## Ranh giới timing và bộ nhớ

System tái dùng timer WP06.5: synchronized warm streaming-generate wall clock,
bao gồm validation/cache allocation/forward/selection/output bookkeeping và per-token
CUDA sync; không gồm model load,tokenization/H2D,generated-ID copy sau timer hoặc report writes.

Policy clock gồm generate,raw-model logprobs,token-ready observer có active-token count/
CUDA sync,D2H,decode/extraction và prefix voting. Không gồm model load,tokenization/H2D,
log/report I/O hoặc đối chiếu stored bank. **TTFT** là readiness của token đầu trong
batch đầu; **first candidate ready** là completion đầu đã decode/extract; **decision
latency** là lúc policy ra quyết định cuối. Không trộn ba thời điểm này.

Policy throughput dùng valid generated tokens gồm EOS của **mọi launched rows** chia
request wall time. Next-token latency pool các interval bên trong batch,không gồm gap
đến batch sau. System decode tok/s dùng B*(N−1)/(tN−t1). Hai workload khác scope/EOS/logprob;
không pool throughput hoặc suy latency online từ thời gian replay offline.

VRAM là PyTorch allocator allocated/reserved,baseline/end/peak theo request,không phải
whole-device usage. Reset peaks mỗi request; empty unused allocator cache trước warmup
ở system condition hoặc question–seed case,không gọi trong timer. Policy warmup bao gồm
mọi method trước measured repeats,nên reserved có thể giữ cache từ method lớn hơn.
Telemetry nvidia-smi trước/sau lưu riêng ngoài timer. MiB=2^20 bytes.

## System results

| L | Mode | TTFT p50/p95 ms | Next-token p50/p95 ms | Decode tok/s p50 | Max peak allocated MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 128 | cached | 83.02 / 86.06 | 75.03 / 90.56 | 13.06 | 222.17 |
| 128 | uncached | 42.41 / 63.17 | 43.09 / 73.89 | 23.86 | 222.01 |
| 512 | cached | 105.15 / 107.60 | 72.43 / 89.22 | 13.30 | 263.09 |
| 512 | uncached | 70.71 / 79.45 | 71.30 / 78.45 | 13.92 | 259.52 |
| 1024 | cached | 122.13 / 138.81 | 72.17 / 90.05 | 13.58 | 359.72 |
| 1024 | uncached | 90.66 / 93.04 | 91.61 / 103.71 | 10.75 | 360.43 |
| 2048 | cached | 206.30 / 213.34 | 73.06 / 90.48 | 13.17 | 708.77 |
| 2048 | uncached | 197.67 / 212.96 | 200.85 / 231.30 | 4.97 | 706.98 |

Ở L2048,median decode throughput cached/uncached là **2.65×**. Prompt ngắn
không cho lợi ích cache trong run này; TTFT cached luôn phải prefill và cấp cache.
Peak allocated L2048 cached708.77MiB,uncached706.98MiB: cache không tự giảm peak,
vì prefill attention vẫn tạo intermediate tensors theo L. Peak reserved tương ứng862/1044MiB.
Đây là host-observed API trên GPU laptop dùng chung desktop; không ngoại suy A100
hoặc optimized serving. Không so phần trăm với timing WP06 cũ khác run/checkpoint.

## Policy results và batch overshoot

Sampled generation giữ source bank:FP32,batch8,top-p0.95,top-k0,T0.8,max_new_tokens128,
EOS thật. Cùng question/seed/batch-start dùng đúng RNG seed recipe của bank. Logical policy
đọc prefix từng candidate sau completed batch,nhưng **mọi8 rows đã sinh đều được charge**.
Greedy là request B1 riêng,không đổi tên sampled first answer thành greedy.

| Policy | TTFT p50 ms | Decision p50/p95 ms | Draws / launched TB | Prefix / physical tokens TB | Max peak allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| greedy | 86.33 | 1897.98 / 2177.92 | 1.00 / 1.00 | 24.00 / 24.00 | 221.06 |
| fixed-k1 | 119.25 | 2142.47 / 2366.92 | 1.00 / 8.00 | 24.00 / 192.25 | 316.82 |
| fixed-k4 | 123.61 | 2129.38 / 2314.82 | 4.00 / 8.00 | 96.25 / 192.25 | 316.82 |
| fixed-k16 | 117.50 | 4228.32 / 4767.99 | 16.00 / 16.00 | 384.50 / 384.50 | 316.83 |
| unanimous-min2 | 113.01 | 2132.09 / 4509.78 | 5.50 / 10.00 | 132.25 / 240.25 | 316.83 |

Fixed-K1 và fixed-K4 có physical work như nhau192.25 tokens,latency khoảng2.14s,
dù prefix-token proxy khác nhau4×. Consensus dùng TB5.5 draws nhưng đã launch TB10 rows.
So với fixed-K16 trên **cùng subset và repeats**:

- Prefix-token saving: **65.60%**.
- Physical valid-generated-token saving: **37.52%**.
- Saving tính từ mean request latency: **38.74%**
  (mean2638.71ms vs4307.23ms); không phải tỷ lệ từ p50 hoặc significance test.

Batch layout giải thích vì sao offline prefix savings không bằng wall-clock savings.
Peak allocated sampled khoảng316.83MiB kể cả fixed-K16 vì batches tuần tự,không launch
16 rows đồng thời; greedy221.06MiB. Mọi policy peak reserved340MiB theo warmed allocator.
Không suy simultaneous-query capacity hoặc memory contention từ workload single request này.

96 sampled measured requests khớp **exact token IDs** với frozen source bank. Repeats và
shared sampled prefixes giữa policies cũng khớp; dedicated greedy không được đối chiếu
với sampled first answer.8 system conditions cũng khớp tokens giữa modes/repeats.
Không có reference reads.4 questions/8 question–seed cases và3 timing repeats không là
120 independent problems. Không báo accuracy hoặc calibrated-policy efficacy từ profile này.
Real confidence-threshold/CGES online để skipped vì chưa có real calibrator/locked threshold;
không dùng synthetic calibrated artifact thay model evidence.

## Evidence và kiểm chứng

- `experiments/wp10_3_online_measurements_20261130.json`: report đầy đủ,raw system timing,
  policy summaries,runtime/protocol/context metadata; có thể render lại trực tiếp.
- `experiments/wp10_3_timing_samples_20261130.json`:120 raw policy timing records,
  bỏ generated IDs/prediction/history; giữ timestamps,counts,peak memory,seed/order và
  output fingerprint. Có thể tính lại summary mà không cần checkpoint hoặc gold.
- Receipt `experiments/wp10_3_validation_20261130.json`: source hashes,Git/tests và bundle.
- Local run: `artifacts/online/` có JSONL đầy đủ,CSV,input manifest,8 condition JSON,
  PNG/SVG. Raw sampled-policy token outputs/source bank và weights giữ local; report
  đã commit chỉ có token IDs của synthetic system workload để audit equivalence.

Full suite **1.027 tests qua trong315.60 giây**,6 tests mới về batch overshoot,
EOS masks,shared outputs,no-gold/inference-only boundaries,CPU integration và guards.
Ruff lint/format,wheel/sdist qua. Installed-wheel CPU smoke đạt; tính lại summaries thật
khớp exact. Vẽ lại PNG từ installed wheel khớp từng byte khi cấm model load/forward.
Biểu đồ đã kiểm tra trực quan; không có performance pass thresholds phụ thuộc hardware.

**WP10.3 hoàn tất measured diagnostic profiling.** Multi-checkpoint/temperature plan WP10.2
chưa được launch. Tiếp theo **WP10.4** tổng hợp benchmark/profiling,ít nhất5 failure cases,
limitations và bảng nghiệm thu; chưa gọi toàn bộ WP10 scientific efficacy đã hoàn tất.
