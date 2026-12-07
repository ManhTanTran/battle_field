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

## Phần B: kiểm tra với heuristic mạnh (chạy trên máy khác)

Từ 9/12 không được đổi model, nên phần này chỉ để đo và chọn. Kế hoạch đầy đủ: `KE_HOACH_PHAN_B.md`.

| Đường dẫn | Nội dung |
|---|---|
| `trong_so/` | 7 model Hard tốt nhất của mình (2 bản chính thức + 5 bản thử nghiệm), xem `trong_so/README.md` |
| `src/heuristics.py` | 5 heuristic: `focus`, `phalanx`, `kite`, `ambush`, `flank` |
| `phan_B/giai_dau_quick_7_12.json` | Kết quả chạy nhanh ngày 7/12 (6 trận mỗi cặp); bảng tóm tắt ở mục 8.3 của `KE_HOACH_PHAN_B.md` |
| `src/tournament.py` | Giải đấu: mỗi model chơi đỏ trên Hard với bot cũ, heuristic, các model khác và base policy (nếu có). Tính điểm theo công thức S_B |

Cài môi trường (Linux hoặc Kaggle, Python 3.10+; trên Windows magent2 khó cài, nên dùng Linux, WSL hoặc Kaggle):
```bash
git clone https://github.com/ManhTanTran/battle_field.git && cd battle_field
pip install magent2==0.3.4 torch numpy
# battle_zones: thư mục có setup.py trong dataset Kaggle kimanh2002/battle-zones (gói của môn học)
pip install /duong/dan/toi/battle_zones_package
```

Chạy:
```bash
python src/tournament.py --quick                                        # 6 trận mỗi cặp, khoảng 10 phút trên CPU
python src/tournament.py --n 50 --base /duong/dan/base_policy_hard.pt   # đầy đủ, nên chạy trên GPU
python src/tournament.py trong_so/mappo_chinh_thuc/hard.pt --no-cross   # một model, chỉ gặp bot và heuristic
python src/tournament.py trong_so/mappo_chinh_thuc/hard.pt trong_so/vdn_chinh_thuc/hard.pt --heuristics-only  # 2 model nộp, chỉ gặp 5 heuristic
```
Kết quả in bảng xếp hạng (S trung bình, S với heuristic, S thấp nhất và đối thủ khó nhất) và lưu `giai_dau.json`.

## Các nhánh khác

| Nhánh | Nội dung |
|---|---|
| `MAPPO` | Trọng số, log và kết quả 3 lần train MAPPO thử nghiệm: train riêng, train liên tục lần 1, lần 2 |
| `VDN` | Thử nghiệm VDN giai đoạn 3 và 4, dò τ, dò hệ số logits, thêm seed |

Số liệu trong hai nhánh này đo trên seed riêng (không phải seed chấm chính thức), 20 trận mỗi dòng.
