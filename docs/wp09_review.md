# WP09.6 — tổng kết evidence và trạng thái nghiệm thu WP09

Ngày 29/11/2026, WP09 đã hoàn tất **implementation, kiểm thử và báo cáo diagnostic**.
Phần scientific acceptance trên model thật còn thiếu: chưa fit real calibrator,
chưa chọn threshold bằng reserved validation, chưa chấm held-out evaluation.
Không gộp các phần này vào trạng thái Done của hiệu quả nghiên cứu.

WP09.6 chỉ audit dữ liệu đã lưu: 6 receipts, 72 file nguồn và 6 canonical source configs.
Tính lại 1.700 decisions/29 methods, 960 prefix signals, reliability và các ca lỗi;
không gọi model, fit calibrator, chạy lại stopping policy hoặc chọn threshold mới.
Auditor: `research/confidence_review.py`; input catalog:
`configs/evaluation/wp09_review.json`.

## Kết luận được bằng chứng hỗ trợ

Với **selected900, 46.148.096 parameters**, bank calibration_fit cố định 20 câu,
3 seeds, 16 candidates/câu–seed cho kết quả:

- Correct candidates0/960; observed oracle coverage@16 bằng0/60 trials.
- Greedy0/20; mỗi sampled method0/60; cả29 methods đều0% exact-match accuracy.
- Numeric extraction/format/EOS hợp lệ960/960. WP09.2 đã kiểm tra lại symbolic answers;
  các ví dụ sai trong báo cáo là đáp án số sai thực sự, không chỉ thiếu `<final>`.
- K16 mean agreement0,9167;39/60 trials unanimous nhưng sai. Raw-agreement ECE0,9167,
  Brier0,8625; các số này chỉ mô tả calibration_fit một lớp, chưa là held-out calibration.
- Trên bank không chứa đáp án đúng, mọi selector chỉ chọn candidate đã có đều có
  accuracy0. Chờ thêm mẫu **trong bank này** không thể lấy được đáp án đúng.

Đây là case study về false consensus và giới hạn capability/coverage của một checkpoint
trên workload đã khóa. Không suy rộng thành mọi model/task đều thất bại, không chứng minh
model đã memorize, và không bác bỏ guarantee của thuật toán khi assumptions khác nhau.
Control cũ6/8 khớp token IDs đã lưu ở WP09.1 hỗ trợ kiểm tra đường load/generation;
không biến control cũ thành kết quả trên workload mới hoặc held-out test.

## Bảng nghiệm thu theo phần

| Phần | Evidence hiện có | Trạng thái |
| --- | --- | --- |
| Benchmark/protocol WP09.1 | Probe48; main200 chia fit60/threshold40/evaluation100; group separation | Khóa ở diagnostic_only |
| Bank WP09.2 |20 câu,3 seeds,K16; ordered outputs/logprobs và dedicated greedy | Engineering đạt; gate calibration không đạt |
| Baselines WP09.3 | Greedy, fixed-K, unanimous-prefix; exact offline replay | Đạt engineering/diagnostic |
| Confidence WP09.4A | Agreement/entropy/logprob, reliability, examples | Đạt diagnostic; một lớp nên discrimination undefined |
| Calibration WP09.4B | Logistic NumPy, artifact/context/partition guards, synthetic held-out | Đạt engineering; chưa fit trên model thật |
| Policy WP09.5 | Raw/calibrated threshold, CGES-style, selection/freeze trước synthetic evaluation | Đạt engineering; chưa chọn threshold thật |
| Synthesis WP09.6 | Audit hashes/lineage; bảng so sánh, reliability,5 lỗi, scope checklist | Hoàn tất review; scientific acceptance vẫn partial |

Nghiệm thu ban đầu “có accuracy–token table, reliability diagram và baseline công bằng”
đã có trong phạm vi diagnostic. Nghiệm thu “hiệu chuẩn confidence trên validation và
chứng minh trade-off chất lượng–compute trên held-out thật” **chưa đạt**.
Implementation có thể tái sử dụng khi có dữ liệu phù hợp; thiếu gate không phải thiếu code.

## Accuracy–cost: model thật

Cùng checkpoint và20 câu; sampled policies dùng đúng cùng thứ tự candidates của bank,
3 seeds vàK16. Greedy được sinh riêng, không thay bằng sampled K1. Mean trước hết theo
seed trong từng câu, sau đó trọng số đều cho20 câu, nên không so tổng token20 greedy
observations với60 sampled observations.

| Phương án minh họa theo protocol, không phải policy được chọn trên pilot | Accuracy | Mẫu TB | Prefix tokens/câu | Batch tokens/câu | Tiết kiệm prefix / batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy riêng |0/20|1,00|24,35|24,35|93,74% /93,74%|
| Fixed-K16 |0/60|16,00|389,27|389,27|0% /0%|
| Unanimous-min2 |0/60|4,10|98,70|223,30|74,64% /42,64%|
| Raw threshold min2/t90 |0/60|3,80|91,30|223,30|76,55% /42,64%|
| CGES-style LNS min2/t90 |0/60|2,17|52,60|194,73|86,49% /49,97%|

Đủ29 methods nằm trong output CSV/JSON.10 calibrated-policy settings **không chạy**
trên model thật vì chưa có real calibrator; không thay bằng synthetic artifact.
29 methods là9 baseline +10 raw-threshold +10 CGES-style settings, không phải29
thuật toán độc lập hay29 phương pháp đã được tối ưu trên held-out.

Prefix tokens là counterfactual sequential cost; batch tokens tính đủ native batch8
đã khởi chạy, kể cả candidates policy chưa đọc. Prompt tokens báo riêng; padded
generation slots chỉ proxy.23.356 sampled +487 greedy generated tokens acquisition
đã trả trước; replay không hoàn lại chi phí cũ. Không gọi savings này là online
latency/VRAM thực đo hoặc hiệu quả giữ chất lượng khi mọi đáp án đều sai.

## Confidence và năm ca dừng sai

Ở n=1, một answer hợp lệ luôn có agreement1 và entropy0; điều này không chứng minh
correctness. Ở n=16, H thô0,1985 nats, H/ln(n)=0,0716. Entropy chuẩn hóa giảm một phần
do mẫu số tăng, không có nghĩa model ngày càng đúng. Raw token logprob còn gồm các
token reasoning/format; không tự trở thành probability của đáp án đúng.

Với một outcome class, AUROC không xác định. ECE=E_w[agreement] và
Brier=E_w[agreement²]. Score hằng0 cũng đạt ECE/Brier0 trên pilot toàn sai;
đó không phải bằng chứng calibration tổng quát. Không fit calibrator hằng để lấp gate.

Quy tắc chọn case: policy CGES-style min2/t90, seed đầu theo bank order;3 câu đầu
boundary-100 và2 câu đầu cross-medium có dừng sai, mỗi question một lần. Không chọn
case theo độ nghiêm trọng rồi coi đó là thống kê đại diện cho population.

| Stratum | Phép tính trong prompt | Answer sinh | Reference | Stop | Raw agreement |
| --- | --- | ---: | ---: | ---: | ---: |
| boundary-100 |105−13|12|92|2|1,0|
| boundary-100 |89−1|8|88|2|1,0|
| boundary-100 |109−53|26|56|2|1,0|
| cross-medium |29−46|33|−17|2|1,0|
| cross-medium |16−55|11|−39|2|1,0|

Cả5 có entropy0 và CGES pseudo-posterior>0,99998, nhưng đều sai. Pseudo-posterior
dựa trên raw response LNS và fixed17 slots, không phải calibrated correctness;
[định nghĩa/adaptation đầy đủ ở WP09.5](wp09_policies.md).

CGES-style min2/t90 dừng sớm sai60/60 trials; unanimous-min2 là51/60. Tuy vậy,
**avoidable stop regret so full-K16 bằng0** và không có correct candidate phía sau.
Cần phân biệt “dừng với đáp án sai” với “dừng làm mất đáp án đúng có thể lấy trong bank”.
Các diagnostics dùng labels/future candidates chỉ sau committed decisions; chúng
không được đưa vào stopping policy.

## Synthetic: kiểm chứng cơ chế, không phải hiệu quả model

[WP09.4B](wp09_calibration.md) có128 authored fit groups và128 disjoint synthetic
assessment groups. Brier0,435656→0,203343, ECE0,478394→0,019146; accuracy không đổi.
Đây là fixture overconfidence tự dựng để kiểm tra fit, chuẩn hóa chỉ từ fit, context,
save/load và prediction boundary. Không báo cáo các số này như calibration của GRAST.

[WP09.5](wp09_policies.md) có64 synthetic threshold groups và64 evaluation groups;
selection đóng băng trước khi tạo evaluation.8 baseline +3 selected policies đều
đạt50% synthetic evaluation accuracy, nhưng đường đi lỗi khác nhau:

| Selected synthetic policy | Mất câu đúng của fixed-K16 | Cứu câu sai của fixed-K16 |
| --- | ---: | ---: |
| Raw threshold min4/t75 |0/192|0/192|
| Calibrated threshold min2/t50 |0/192|0/192|
| CGES-style min2/t90 |48/192|48/192|

192 là question–seed observations trên64 authored groups, không là192 câu độc lập.
Ràng buộc selection chỉ giữ **net accuracy regret≤0,05**, nên48 mất/48 cứu có thể
triệt tiêu trong accuracy tổng. Nếu cần giảm harmful stops theo từng nhóm, nghiên
cứu sau phải khóa tiêu chí đó trước threshold selection; không sửa criterion dựa
trên evaluation hiện tại.

## Audit, tái lập và giới hạn bằng chứng

Một lệnh dựng lại review từ kết quả đã lưu:

```powershell
python -u -m llm_scratch.research.confidence_review `
  --config configs/evaluation/wp09_review.json
```

Không cần weights hoặc GPU; cần các artifacts được pin trong input catalog.
Receipt fingerprints khóa6 phase;72 artifact/receipt files kiểm tra byte SHA256.
6 source configs kiểm tra canonical JSON fingerprint để CRLF/LF không đổi semantics;
original byte hashes trong historical receipts được giữ như provenance, không coi
khác newline là thay đổi scientific config. Bank payload/tokenizer/plan cũng được
xác minh theo manifest/fingerprint riêng. Không cho output ghi vào evidence roots.

Auditor so recorded implementation fingerprints với metadata **của run lịch sử**,
không ép chúng bằng package source hiện tại. Tính lại correctness/token costs từ
committed observed answers, audit source prefix signals và đối chiếu metrics các phase;
không fit hoặc chạy lại policy để tạo quyết định mới.5 ca lỗi có full prompt, seed,
score và chi phí trong `error_cases.json`. Scope guards từ chối receipts cho biết đã
fit/chấm held-out thật vì khác contract review này.

WP09.6 chỉ đọc20 canonical pilot references. Theo source reports,40 reserved threshold
và100 evaluation questions chưa được dùng để chọn/chấm policy thật. Không diễn đạt
điều này thành “mọi byte reference chưa từng được đọc”: WP09.1 có integrity/symbolic
checks; điều được bảo toàn là ranh giới **fitting/selection/evaluation**.

Output có `report.md/json`, `real_metrics.json`, CSV29 methods, raw reliability,
real summary PNG/SVG, synthetic gain/loss PNG/SVG và provenance. Receipt nghiệm thu:
`experiments/wp09_6_validation_20261129.json`; portable kit không chứa weights.
Các raw files/scored labels chỉ giữ local; small metrics/receipt và tài liệu được versioned.

**Đóng WP09 engineering/diagnostic; scientific efficacy giữ trạng thái chưa chứng minh.**
Bước tiếp theo có thể dùng report này cho phần Results/Limitations của đồ án và demo.
Nếu tiếp tục nghiên cứu efficacy, cần protocol mới có workload giải được cả đúng/sai
ở nhiều nhóm độc lập, đủ validation support, rồi mới fit calibrator/chọn threshold
và mở held-out sau freeze. Không đổi benchmark hoặc sử dụng reserved evaluation để
cứu kết quả hiện tại, và không tự mở thêm vòng SFT trong review này.
