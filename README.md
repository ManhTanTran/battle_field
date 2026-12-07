# MAgent Battle-Zones: kết quả phần A

Train hai thuật toán MARL bằng self-play cho bài MAgent Battle-Zones. Base policy chỉ dùng để đánh giá, không dùng để train, khởi tạo hay chọn checkpoint.

## Bản nộp phần A

| Notebook | Thuật toán | Cách train | Thời gian train |
|---|---|---|---|
| `notebooks/A_policy_based.ipynb` | MAPPO | Train riêng: Hard 35 phút, Easy 20 phút, đều từ đầu | 55,3 phút |
| `notebooks/A_value_based.ipynb` | VDN (soft-Q, τ = 0,03, V toàn bản đồ, Munchausen) | Train liên tục: Easy 20 phút, rồi train tiếp trên Hard 30 phút | 50,2 phút |

Cả hai chạy trên GPU Kaggle T4, seed train 1. Self-play: 75% trận đấu với chính nó, 25% với phiên bản cũ. Sau khi train, mỗi chế độ chọn bản cuối hoặc bản trung bình trọng số bằng tỉ lệ thắng trước 3 bot viết tay (rush, hold3, retreat), không dùng base policy.

Kết quả đánh giá chính thức (hàm `evaluate` và seed 2026_12_16 của bộ khởi đầu, policy chơi đỏ):

| Train → Đánh giá | Số trận | MAPPO gặp base | VDN gặp base | Gặp random (cả hai) |
|---|---|---|---|---|
| Easy → Easy | 20 | thắng 100%, mất 42,2% quân | thắng 95%, mất 61,8% quân | thắng 100% |
| Hard → Hard | 50 | thắng 100%, mất 25,6% quân | thắng 100%, mất 39,8% quân | thắng 100% |
| Easy → Hard | 50 | thắng 98%, mất 45,7% quân | thắng 88%, mất 61,7% quân | thắng 100% |

Policy đề cử cho phần B: **`mappo_hard.pt`** (xem trước S_B với base: 0,974; VDN 0,957).

## Thư mục

| Đường dẫn | Nội dung |
|---|---|
| `phan_A/` | 4 policy (`mappo_easy.pt`, `mappo_hard.pt`, `vdn_easy.pt`, `vdn_hard.pt`), `results_A.json` (12 dòng), log hai lần chạy chính thức, hướng dẫn nộp |
| `notebooks/` | Hai notebook nộp. Sinh từ `tools/build_official.py` |
| `src/` | Mã train và đánh giá: `mappo.py`, `vdn.py`, `selfplay.py`, môi trường song song `fast_env.py`/`par_env.py`, bot `bots.py`, chọn checkpoint `select_ckpt.py`, đánh giá `official_eval.py`, `subtask_a.py`, `subtask_b.py` |
| `tools/` | `build_official.py` sinh notebook nộp, `kaggle_run.py` đẩy notebook lên Kaggle và tải kết quả |

Phần B: trong ô cấu hình của notebook, đặt `POLICY_PATHS` và `BASELINE_PATHS` thì notebook bỏ qua train và chỉ chạy đánh giá, ghi `results_B.json`.

## Các nhánh khác

| Nhánh | Nội dung |
|---|---|
| `MAPPO` | Trọng số, log và kết quả 3 lần train MAPPO thử nghiệm: train riêng, train liên tục lần 1, lần 2 |
| `VDN` | Thử nghiệm VDN giai đoạn 3 và 4, dò τ, dò hệ số logits, thêm seed |

Số liệu trong hai nhánh này đo trên seed riêng (không phải seed chấm chính thức), 20 trận mỗi dòng.
