# Trọng số theo phiên bản

Mỗi thư mục là một phiên bản trong `experiments/configs/<id>.json`. Tất cả là TorchScript, nhận `(N,13,13,7)` và trả logits `(N,21)`.
Base policy của môn học không có ở đây (tải từ Kaggle `kimanh2002/base-policy`, truyền bằng `--base`); nó chỉ dùng để đánh giá.

| Thư mục | Nội dung | Trạng thái |
|---|---|---|
| `v01_mappo/` | `hard.pt` = `mappo_hard.pt` (**đề cử Subtask B**), `easy.pt` = `mappo_easy.pt` | Bản nộp Subtask A |
| `v02_vdn/` | `hard.pt` = `vdn_hard.pt`, `easy.pt` = `vdn_easy.pt` | Bản nộp Subtask A |
| `v00a`–`v00e` | Mô hình phát triển cũ (nhánh `MAPPO`, `VDN`) | Đối thủ đánh giá / thành viên league |
| `v00a_qmix/` | `qmix_hard.pt`, `qmix_easy.pt` của nhóm | Đối thủ đánh giá (`pool`) |
| `v04b_mappo_league/` | League vòng 1 (`hard.pt`) | Vượt 60 phút, chỉ để so sánh |
| `v05c_mappo_league2/` | League vòng 2 (`hard_avg.pt` của lần chạy) | Vượt 60 phút, mạnh nhất |
| `v08b_mappo_lg3/` | 30' + 15' league 3 mô hình cũ (`hard_avg.pt` của lần chạy) | Ứng viên trong 60 phút |

Bản sao byte-for-byte của 4 file đã nộp nằm ở `submissions/phan_A/`.
