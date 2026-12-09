# MAgent Battle-Zones: MARL self-play (MAPPO & VDN)

Train hai thuật toán MARL bằng self-play cho bài MAgent Battle-Zones. Base policy của môn học chỉ dùng để **đánh giá**,
không dùng để train, khởi tạo hay chọn checkpoint. Mỗi notebook train tối đa **60 phút** (cả Easy và Hard).

- **Bảng so sánh mọi phiên bản:** [`experiments/LEADERBOARD.md`](experiments/LEADERBOARD.md)
- **Kiến trúc mã và cách thêm một phiên bản mới:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Kế hoạch và nhật ký thí nghiệm phần B:** [`docs/KE_HOACH_PHAN_B.md`](docs/KE_HOACH_PHAN_B.md)

## 1. Cấu trúc kho mã

```text
battle_field/
├── bzrl/                         # Mã lõi (package Python), dùng chung cho mọi phiên bản
│   ├── env/                      #   Môi trường song song: fast_env.py (1 trận), par_env.py (nhiều tiến trình)
│   ├── baselines/                #   Đối thủ không học: bots.py (random, rush, hold3, retreat), heuristics.py (focus, phalanx, kite, ambush, flank)
│   ├── methods/                  #   Thuật toán train
│   │   ├── selfplay.py           #     Self-play chung: bản cũ, bot, league, end_bonus, red_fraction, log
│   │   ├── mappo.py              #     MAPPO: actor CNN dùng chung + critic tập trung
│   │   └── vdn.py                #     VDN soft-Q (τ, Munchausen, V tập trung)
│   └── eval/                     #   Đánh giá
│       ├── official_eval.py      #     Hàm evaluate + seed chấm chính thức của môn
│       ├── measure.py            #     Đấu nhanh song song (seed riêng)
│       ├── select_ckpt.py        #     Chọn bản cuối / trung bình trọng số bằng bot (không dùng base)
│       ├── tournament.py         #     Giải đấu nhiều mô hình × đối thủ, điểm S_B
│       └── subtask_a.py, subtask_b.py   # Bảng kết quả Subtask A / B
│
├── experiments/                  # Mỗi lần thử = một phiên bản, so với các phiên bản khác và baseline
│   ├── configs/<id>.json         #   Phiên bản: mô tả, thay đổi so với bản cha, lệnh train, phút train, Kaggle slug, trọng số, trạng thái, kết luận
│   ├── results/<id>/             #   Số liệu: benchmark.json (chuẩn), giai_dau.json / cheo.json (giải đấu cũ), kaggle_log.txt
│   ├── run.py                    #   Train một phiên bản trên Kaggle GPU + benchmark chuẩn, tải kết quả về
│   ├── benchmark.py              #   Benchmark chuẩn: cùng đối thủ, cùng seed cho mọi phiên bản
│   ├── leaderboard.py            #   Sinh LEADERBOARD.md từ configs + results
│   └── LEADERBOARD.md            #   Bảng so sánh (tự sinh)
│
├── models/<id>/                  # Trọng số TorchScript theo phiên bản (xem models/README.md)
├── kaggle/                       # Chạy trên Kaggle: kaggle_run.py (đóng gói & chạy notebook), build_official.py (sinh notebook nộp)
├── submissions/                  # Bài nộp, đóng băng
│   ├── phan_A/                   #   2 notebook đã nộp, 4 policy, results_A.json, log, hướng dẫn nộp
│   └── phan_B/                   #   Kết quả giải đấu phần B
├── tests/                        # Kiểm tra: khớp môi trường nhanh với môi trường gốc, đo bot/policy với base
└── docs/                         # Kiến trúc, kế hoạch phần B
```

## 2. Bản nộp Subtask A

| Phiên bản | Notebook | Thuật toán | Cách train | Phút train |
|---|---|---|---|---|
| `v01_mappo` | `submissions/phan_A/notebooks/A_policy_based.ipynb` | MAPPO | Train riêng Hard 35 + Easy 20 phút, đều từ đầu | 55,3 |
| `v02_vdn` | `submissions/phan_A/notebooks/A_value_based.ipynb` | VDN (soft-Q τ0,03, Munchausen, V tập trung) | Easy 20 phút → cùng trọng số Hard 30 phút | 50,2 |

Đánh giá chính thức (seed 2026_12_16, policy cầm đỏ):

| Train → Đánh giá | Số trận | MAPPO gặp base | VDN gặp base | Gặp random |
|---|---|---|---|---|
| Easy → Easy | 20 | thắng 100%, mất 42,2% quân | thắng 95%, mất 61,8% quân | thắng 100% |
| Hard → Hard | 50 | thắng 100%, mất 25,6% quân | thắng 100%, mất 39,8% quân | thắng 100% |
| Easy → Hard | 50 | thắng 98%, mất 45,7% quân | thắng 88%, mất 61,7% quân | thắng 100% |

Policy đề cử phần B: **`mappo_hard.pt`** (S_B xem trước với base 0,974; VDN 0,957). Phần B: trong ô cấu hình của notebook chỉ đặt
`POLICY_PATHS` và `BASELINE_PATHS`, notebook bỏ qua train và ghi `results_B.json`.

## 3. Lịch sử phiên bản (tóm tắt; đầy đủ ở `experiments/LEADERBOARD.md`)

| Phiên bản | Ý tưởng | ≤ 60' | Thắng v01 (đỏ) | Kết luận |
|---|---|---|---|---|
| `v01_mappo` | Self-play + bản cũ | ✔ | — | **Đã nộp** |
| `v02_vdn` | VDN soft-Q liên tục Easy → Hard | ✔ | — | **Đã nộp** |
| `v03a/b` | Thêm bot heuristic vào train, thưởng giữ quân | ✔ | 0% | Quá chuyên biệt cho bot |
| `v04a/b` | Train tiếp v01 với league 5 mô hình cũ | ✘ | 62% / 84% | League có hiệu quả, nhưng vượt giờ |
| `v05c/d` | League vòng 2, 9 thành viên, PFSP | ✘ | 94% / 74% | Mạnh nhất, vượt giờ |
| `v06a/b` | 60': league từ snapshot của chính nó | ✔ | — | Không thêm gì |
| `v07a/b` | 60': 2–3 lần train song song | ✔ | ≤ 57% | Máy 4 CPU, mỗi bản chậm một nửa |
| `v08a/b` | 60': 30' từ đầu + 15' league 1 / 3 mô hình cũ | ✔ | 48% / **80%** | `v08b` là ứng viên (cần lặp seed) |

## 4. Cài đặt và chạy

```bash
git clone https://github.com/ManhTanTran/battle_field.git && cd battle_field
pip install magent2==0.3.4 torch numpy
pip install /duong/dan/toi/battle_zones_package      # thư mục có setup.py trong dataset Kaggle kimanh2002/battle-zones
```
(Trên Windows magent2 khó cài, nên dùng Linux, WSL hoặc Kaggle.) Mọi lệnh chạy từ thư mục gốc của repo:

```bash
python -m bzrl.methods.mappo hard 35 hard.pt 1                          # train MAPPO Hard 35 phút, seed 1
python -m bzrl.eval.tournament models/v01_mappo/hard.pt --heuristics-only  # một mô hình gặp 5 heuristic
python experiments/benchmark.py v01_mappo --n 50 --base /duong/dan/base_policy_hard.pt
python experiments/qmix_arena.py --quick                                # QMIX Hard gặp attack/defense, 1 trận mỗi phe
python experiments/run.py <id>                                          # train + benchmark trên Kaggle GPU
python experiments/leaderboard.py                                       # cập nhật bảng so sánh
```

Đấu trường QMIX lưu kết quả theo phe và SHA-256 checkpoint trong `experiments/results/v00a_qmix/`.
Bỏ `--quick` để chạy 50 trận mỗi phe với giới hạn 500 bước mỗi trận. Dùng `--setting easy` để chọn checkpoint Easy.

## Các nhánh khác

| Nhánh | Nội dung |
|---|---|
| `MAPPO` | Trọng số, log và kết quả 3 lần train MAPPO thử nghiệm (nguồn của `v00a`–`v00c`) |
| `VDN` | Thử nghiệm VDN giai đoạn 3 và 4 (nguồn của `v00d`, `v00e`) |
