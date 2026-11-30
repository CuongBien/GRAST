# WP11.2 - English IEEE report

Nhánh `feat/wp11-2-ieee-paper`, tiếp nối WP11.1 `a19bebb`.

Đầu ra chính: [báo cáo IEEE 7 trang](../output/pdf/grast_paper.pdf), tiếng Anh,
hai cột, dùng `IEEEtran` conference mode. Tác giả **Bien Cao Cuong**, Faculty of
Information Technology, Da Nang University of Science and Technology theo thông
tin người dùng cung cấp. Có đủ Methodology, Experimental Setup, Results,
Discussion, Ethics & Limitations và Reproducibility Statement.

Source sửa được: `reports/paper/manuscript.tex`, `paper_metadata.json`,
`references.bib`. Builder dựng 6 bảng, 3 hình vector và numeric macros từ receipt
versioned; audit 29 source hashes và 55 assertions của WP11.1 trước khi build.
Reliability bins được xuất từ bảng đã audit WP10.4, kiểm lại ECE; không đọc raw
bank/weights hoặc thực hiện inference/train/thu mẫu mới.

Chạy từ repo với documentation dependencies, Tectonic và Poppler:

```text
python reports/paper/build_ieee_paper.py
```

Lần đầu trên máy chưa cache TeX resources có thể thêm `--allow-download`.
Dependencies và giới hạn tái lập ở [paper workspace](../reports/paper/README.md).
Builder xuất thêm `dist/grast-wp11-2-paper-source.zip` để biên dịch LaTeX riêng.
Không nhúng weights, raw sample bank hoặc dữ liệu huấn luyện vào ZIP.

[Paper review](../reports/paper/paper_review.md) đối chiếu 9 mục rubric, scope
kết quả, các giới hạn scientific và việc còn lại. Báo cáo giữ riêng development
gate, historical test/GSM8K, fit pilot và online subset. Không gọi pilot toàn sai
là calibrated/held-out efficacy. Receipt: `experiments/wp11_2_validation_20261130.json`.

Tiếp theo **WP11.3: demo, README và one-command reproduction**, kiểm thử ở môi
trường cài sạch; sau đó WP11.4 slides, Q&A, dry run và final freeze. Báo cáo chưa
được nộp. IEEE template variant cụ thể theo lớp và quy tắc tính references trong
giới hạn trang chưa được giảng viên xác nhận; hiện dùng chuẩn conference mặc định.
