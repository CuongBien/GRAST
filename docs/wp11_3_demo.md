# WP11.3 - CLI demo, README and reproducibility

Ngày 30/11/2026, nhánh `feat/wp11-3-demo-reproducibility`, tiếp nối WP11.2
`041efd5`. Phase này không train/thu bank mới và không mở held-out evaluation.

## Đầu ra

- `grast demo`: CLI dùng selected-900 thực, chế độ reasoning/text, greedy hoặc
  temperature/top-k/top-p, native context1024, FP32, seed và cache. Không nhận gold;
  correctness/calibrated confidence để null, không gọi format-valid là answer đúng.
- `grast reproduce --kit PATH.zip`: một lệnh sau khi cài dependency, kiểm manifest
  và package fingerprint, tái audit frozen WP10.4, đối chiếu10 file kết quả/5 PNG,
  rồi sinh hai lần cùng seed bằng checkpoint thật và so token IDs exact.
- [README hiện tại](../README.md) và [hướng dẫn độc lập](wp11_demo.md) có prerequisites,
  đường dẫn assets, kết quả kỳ vọng, output, CPU/CUDA và cách đóng gói/cài wheel.
- `scripts/build_demo_kit.py` tạo kit ZIP có selected weights, tokenizer, wheel và
  evidence; kit có **raw sample bank**, chỉ giữ local. Source wheel/sdist không
  chứa weights, raw bank hay cache. Gói ZIP và receipt cạnh nó bị Git-ignore.

## Nghiệm thu thực tế

Đã tạo virtualenv mới, cài wheel không editable cùng PyTorch2.9.1+cpu,
NumPy2.4.6/Matplotlib3.11.2, chạy Python isolated mode `-I` từ ngoài source.
Lệnh full reproduction qua:10 file JSON/CSV/Markdown khớp, cả5 PNG giống từng byte,
report fingerprint giữ nguyên, hai demo seed42 có token IDs exact. Import được xác
nhận từ `clean-venv/Lib/site-packages`, không từ `src/`.

Chạy thêm `--results-only` với model construction/load/forward, demo generation,
calibration fit, threshold selection và new bank/replay bị thay bằng hàm báo lỗi:
vẫn tái tạo được10 files/5 PNG, status `results_only`, không giả nhận full acceptance.
Text sampling được chạy thật riêng và lưu provenance; không thêm vào benchmark.

**1.048 tests qua trong347,00 giây**, gồm14 cases mới về CLI/tiny checkpoint,
Unicode/literal specials, seed repeat, context/CUDA failure, asset tampering,
archive traversal/duplicates/links/catalog, result equality. Ruff lint/format đạt.
Không chạy lại training hoặc GPU profiling; chỉ re-audit clock samples lịch sử.
Dependencies công khai cần tải bổ sung khi tạo môi trường mới; runtime reproduction
không dùng mạng sau khi cài xong và có kit.

Receipt: `experiments/wp11_3_validation_20261130.json`. Các runs/provenance nằm dưới
`artifacts/wp11-3/`, không stage vào Git. Git-ignore prune output dirs sâu để tránh
Git duyệt đường dẫn quá dài trên Windows.

## Giới hạn và bàn giao

Kết quả demo có thể sai; ví dụ prompt smoke không là benchmark accuracy. Pilot
thật vẫn toàn sai, scientific acceptance giữ `partial_not_heldout_efficacy`.
Không fit calibrator/chọn threshold hoặc giả dùng historical GPU clocks thành
profiling mới. Fresh host verification chỉ trên Windows CPU, không nhận là mới
verify Colab/Linux/macOS. CLI đáp ứng lựa chọn CLI/Gradio của WP11; không thêm UI
dependency để chạy lại scientific pipeline.

WP11.4 còn slides/Q&A, dry run, kiểm rubric cuối, cập nhật reproducibility statement
của paper snapshot WP11.2 và final freeze/tag. Chưa nộp hoặc publish kit/weights/raw
bank, chưa đẩy phase này lên GitHub. Không tự mở train/collection để đổi partial
scientific thành pass.
