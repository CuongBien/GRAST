# WP11.1 - Proposal, report outline and evidence

Ngày 30/11/2026. Nhánh `feat/wp11-1-proposal-and-claims`, baseline WP10.4
`d38bb9405d5cf612e1d9ddecc25b9f0627123a2f`.

Người dùng chốt **tiếng Anh, báo cáo IEEE hai cột**, cung cấp rubric chính thức
9 mục tổng 100%. Phase này chuẩn bị nội dung từ evidence đã đóng, không mở
training/collection hoặc tự đánh dấu nộp bài.

## Đầu ra

- [Proposal PDF 2 trang](../output/pdf/grast_proposal.pdf), source JSON và builder;
  có kiến trúc/hyperparameters, giả thuyết, benchmark, timeline và tài liệu tham khảo.
- [Outline IEEE](../reports/paper/outline.md): ngân sách dự kiến 7 trang, đủ các
  phần yêu cầu, kế hoạch bảng/hình và ranh giới claim.
- [Rubric matrix](../reports/paper/rubric.md): 8 mục 10%, 1 mục chuyên sâu 20%; có
  evidence, phần thiếu và phase tiếp theo. Không quy đổi readiness thành điểm.
- [Claim ledger](../reports/paper/claims.md): 16 claim, 25 source files, 55 exact
  JSON assertions; giữ riêng development gate, historical tests/GSM8K, fit pilot
  và online timing subset.
- [Requirements/source record](../reports/paper/requirements_sources.md) và
  [hướng dẫn dựng/audit](../reports/paper/README.md).

## Kiểm chứng

Checker không load model hoặc đọc weights/raw bank; kiểm source hashes, JSON
pointers, matrix đồng nhất và rubric 100%. Builder kiểm đúng 2 trang và section
không tràn trang; hai trang được render/kiểm tra trực quan. Các số liệu mô hình
và thực nghiệm dẫn lại receipt WP04-WP10; phase này không chạy lại ML regression.
Receipt: `experiments/wp11_1_validation_20261130.json`.

## Phạm vi còn lại

WP11.2 viết/render full report IEEE 6-8 trang; WP11.3 demo/README/one-command và
clean-install checks; WP11.4 slides, Q&A, dry run và freeze. Tên tác giả/đơn vị,
IEEE template cụ thể và quy tắc tính trang references chưa có; không bịa thông tin.

Acceptance scientific vẫn partial: chưa có controlled checkpoint/temperature
comparison hoặc real calibrator/locked threshold/held-out efficacy. Không dùng
pilot toàn sai để tuyên bố stopping giữ accuracy hoặc cải tiến thuật toán mới.
Phần rubric cải tiến chỉ có các so sánh đo thực với scope; người chấm quyết định
cách tính điểm, không tự mặc định cache được tính hai lần.
