# WP10.2 — modal saturation, correlated errors và paired ablation

Ngày 29/11/2026 đã triển khai và chạy offline analysis trên frozen pilot WP09:
20 calibration_fit questions,3 seeds,K16,960 candidates; selected900,T0,8.
Đây là phân tích hữu hạn của bank đã có. Không sinh mẫu, train, fit calibrator,
chọn threshold hoặc chấm threshold/evaluation/test trong phase này.

## Chạy lại

Từ repository với environment WP10.1:

```powershell
uv run --no-sync grast analyze-bank --config configs/evaluation/wp10_analysis.json
```

Có thể dùng `python -u -m llm_scratch.evaluation.offline_analysis --config ...`.
CLI luôn in bắt đầu, hoàn thành từng collection và đường dẫn run. Mỗi run giữ
config snapshot, Git/runtime metadata, logs và input checksums; không cần weights/GPU.

Protocol `experiments/wp10_analysis_protocol_v1.json` và prospective plan
`experiments/wp10_ablation_plan_v1.json` được commit tại `2c3a578` trước phân tích.
Config pin checksum registry WP10.1, cohort/protocol/plan fingerprints và source bank.

## Định nghĩa và giới hạn

- **Mode:** plurality của canonical valid answers; tie chọn class xuất hiện trước.
  Invalid không thắng nhưng vẫn nằm trong denominator. Entropy gồm một invalid bucket;
  all-invalid có entropy0 nhưng valid classes0 và không được đánh dấu stable winner.
- **Độ ổn định:** winner tại K giữ nguyên ở **mọi integer prefix K..16**. Kiểm tra
  cả prefix giữa các mốc1/2/4/8/16, tránh bỏ sót đổi mode rồi quay lại.
  Đây là retrospective diagnostic có nhìn future bank, không được đưa vào stopping policy.
  Stability tại K16 là trivial endpoint, không chứng minh hội tụ hoặc giới hạn K→∞.
- **Novelty:** số class đáp án valid khác nhau; class mới trên mỗi draw bổ sung so với
  mốc K trước. Invalid không được tính thành đáp án mới. Novelty không đồng nghĩa đúng.
- **Lỗi tương quan:** error indicator bằng1 nếu sai hoặc invalid. Với matched pair,
  `phi=(P11−P1*P2)/sqrt(P1*(1−P1)*P2*(1−P2))`. Nếu một margin constant, phi null.
  Joint-error rate1 không cho phép tự điền correlation1.
- **Same wrong answer:** hai dự đoán cùng canonical answer và cùng sai; invalid không
  được tính là cùng đáp án, nhưng vẫn trong denominator của mọi matched pairs.

Hai loại pair: candidate slots i<j ở K16, gộp seeds trong question; và plurality
giữa từng cặp trial seeds ở mỗi K, matched theo question. Các số mô tả variation
trên questions, có thể phản ánh độ khó chung; không xác định nguyên nhân phụ thuộc
sampling. Không ước lượng effective sample size, p-value hoặc IID error bars.

Các mean đều lấy trung bình seeds trong question trước rồi trọng số đều questions.
Repeated seeds, overlapping prefixes và slot pairs không tăng số câu độc lập.
Gold chỉ được gắn trong scorer; `distribution_path` không nhận references và bank gốc
giữ nguyên checksum. All future-looking/labelled diagnostics lưu ngoài bank.

## Kết quả model pilot

| K | Modal share | Số class valid TB | Winner giữ nguyên tới16 | Class mới/draw bổ sung |
| --- | ---: | ---: | ---: | ---: |
|1|1,0000|1,0000|93,33%|1,0000|
|2|0,9250|1,1500|93,33%|0,1500|
|4|0,9292|1,2667|95,00%|0,0583|
|8|0,9313|1,3833|96,67%|0,0292|
|16|0,9167|1,5000|100% (endpoint)|0,0146|

Mọi modal winner và mọi candidate vẫn sai, nên stable-wrong rate bằng stability rate.
Trong pilot này, thêm samples chủ yếu lặp lại cùng đáp án sai: **87,4583%** matched
candidate-slot pairs là cùng canonical wrong answer. Plurality giữa hai seeds ở K16
cho cùng đáp án sai **93,3333%**. Đây là hai mức tổng hợp khác nhau.

Tất cả binary error indicators đều1, nên **toàn bộ405 correlation rows có phi null**,
status `undefined_constant_error_indicator`. Không kết luận correlation cao/thấp từ
pilot một lớp lỗi; chỉ kết luận được quan sát lặp đáp án sai mạnh trong bank này.

## Ablation đã chạy và dữ liệu còn thiếu

Đã chạy paired K ablation trên **cùng ordered bank**: K1→2/4/8/16 và các adjacent
contrasts2→4,4→8,8→16. Có7 contrasts ×3 scopes =21 rows, không regenerate samples.
Accuracy/coverage deltas đều0. K1→16 thêm trung bình **364,95 prefix tokens/trial**,
không tăng số bài giải được. Đây là token proxy offline, không phải latency online.

Engine cũng hỗ trợ checkpoint/temperature contrasts. Chỉ chấm khi đúng một factor
thay đổi và cohort/labels, tokenizer, architecture, generation còn lại, source runtime,
precision, batch/RNG/logprob protocols, toàn bộ source implementation fingerprint,
seed layout và K budget khớp. Changed controls được xuất trong pair audit; không tự pool.
Matching seed labels không đảm bảo identical RNG paths giữa checkpoint SHAs.

Current registry chỉ có một checkpoint và một temperature: factor contrast tables
để `no_controlled_contrast_collected`; chưa có kết quả thực nghiệm cho hai axes này.
Authored positive/negative fixtures kiểm chứng engine, không thay model evidence.

## Prospective collection budget — chưa thực hiện

Plan khóa cùng20 pilot questions; checkpoints selected2200 và easy-recovery selected900,
T={0,5;0,8;1,0},seeds42/43/44,K16. Giữ FP32,batch8,top-p0,95,top-k0,
max_new_tokens128, cùng tokenizer/architecture/runtime/collector implementation.
Đây là diagnostic factor study, không phải power calculation hay thêm một vòng SFT.

| Budget | Candidates | Trần generated tokens |
| --- | ---: | ---: |
| Toàn bộ2 CP ×3 T ×20 Q ×3 seeds ×16 |5.760|737.280|
| Có thể tái dùng bank hiện tại, nếu mọi control khớp |960|122.880|
| Cần sinh mới nếu tái dùng được |4.800|614.400|

Reuse là **có điều kiện**, chưa được bảo đảm cho một run tương lai. Nếu chuyển GPU,
runtime hoặc collector implementation, thu mới toàn bộ6 collections dưới cùng controls:
5.760 candidates, trần737.280 generated tokens. Không trộn source banks để gọi controlled.
Không tái dùng WP08 pilot cho comparison này: cohort,top-k,max_new_tokens khác.

Plan chỉ là tài liệu executable-validation cho arithmetic/provenance, không tự launch
collection. Nó không chọn checkpoint/T thắng cuộc hoặc threshold.40 threshold questions
và100 evaluation questions tiếp tục ngoài phạm vi phase; không dùng test chọn threshold.

## Outputs và nghiệm thu

Trong `<run>/artifacts/analysis/`:

- `analysis_results.json`, `input_manifest.json`: protocol, results, source SHA và controls.
- `modal_cells.csv`:15 overall/difficulty/K aggregate cells.
- `modal_trials.scored.jsonl`:300 question–seed–prefix diagnostic rows.
- `error_pairs.csv`:405 rows =120 slot pairs ×3 scopes +3 seed pairs ×5 K ×3 scopes.
- `k_ablations.csv`:21 paired contrasts; `factor_pair_audit.csv`, `factor_ablations.csv`.
- `figures/<collection>/<checkpoint>/modal_errors.png/svg`.

Receipt: `experiments/wp10_2_validation_20261129.json`. Full local suite **1.021 tests
qua trong224,54 giây**;9 new analysis tests và3 benchmark-registry regression tests qua.
Ruff lint/format và wheel/sdist build qua. Wheel và portable ZIP sau giải nén cho8 file
JSON/CSV/JSONL khớp từng byte với source khi chặn inference/load, calibration fit,
threshold selection và policy replay. Biểu đồ PNG đã được kiểm tra trực quan.

WP10.2 đạt phần offline analysis và thiết kế ablation. Multi-checkpoint/temperature
collection chưa thực hiện; không gọi toàn bộ WP10 đã hoàn tất. Bước tiếp theo là
**WP10.3 online profiling**: đo riêng latency/VRAM thực tế, giữ offline token proxies
tách khỏi online measurements. WP10.4 sẽ tổng hợp error cases và nghiệm thu cuối.
