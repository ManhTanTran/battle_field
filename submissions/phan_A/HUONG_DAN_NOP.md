# Nộp phần A (hạn 23:59 thứ Ba 8/12/2026)

## File trong thư mục này
| File | Nguồn | Ghi chú |
|---|---|---|
| `mappo_easy.pt` | `ket_qua/bz-step5-mappo/` | bản trung bình (thắng bot 98,3% so với bản cuối 89,2%) |
| `mappo_hard.pt` | `ket_qua/bz-step5-mappo/` | bản cuối (thắng bot 100% so với bản trung bình 98,3%); **đề cử cho phần B** |
| `vdn_easy.pt` | `ket_qua/bz-step5-vdn/` | bản trung bình (75,8% so với 30,8%) |
| `vdn_hard.pt` | `ket_qua/bz-step5-vdn/` | bản trung bình (88,3% so với 86,7%) |
| `results_A.json` | gộp `results_A_mappo.json` + `results_A_vdn.json` | 12 dòng (2 thuật toán × 3 thí nghiệm × 2 đối thủ), seed đánh giá 2026_12_16 |

Cả 4 file `.pt` là TorchScript, nhận `(N,13,13,7)` và trả `(N,21)` (đã kiểm tra ở máy). Mã băm trùng với file Kaggle xuất ra.

## Notebook đã chạy trên Kaggle (GPU T4, có output)
| Notebook nộp | Phiên bản Kaggle | Thời gian train |
|---|---|---|
| `A_policy_based.ipynb` (MAPPO) | https://www.kaggle.com/code/tantranmanh/bz-step5-mappo | 55,3 phút |
| `A_value_based.ipynb` (VDN) | https://www.kaggle.com/code/tantranmanh/bz-step5-vdn | 50,2 phút |

Mã nguồn hai notebook trên Kaggle trùng từng ô với `notebooks/A_policy_based.ipynb` và `notebooks/A_value_based.ipynb`.

## Việc người nộp tự làm
1. Mở từng link Kaggle, kiểm tra trang có output, lấy link phiên bản (Version) để nộp.
2. Hai notebook đang để **riêng tư**. Chia sẻ cho giảng viên/trợ giảng theo hướng dẫn của môn (chia sẻ trực tiếp hoặc để công khai).
3. Tải bản notebook đã chạy có output (File → Download notebook) nếu môn yêu cầu nộp file `.ipynb`.
4. Nộp: 2 link Kaggle, 4 file `.pt`, `results_A.json`, tên policy đề cử phần B: **`mappo_hard.pt`**.

Sau khi nộp không sửa hai notebook nữa. Phần B chỉ đổi đường dẫn trong ô cấu hình.
