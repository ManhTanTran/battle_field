# Kiến trúc mã và quy trình thử nghiệm

## Ba lớp tách bạch

1. **`bzrl/`: mã lõi dùng chung.** Thuật toán (`methods/`), môi trường (`env/`), đối thủ không học (`baselines/`), đánh giá (`eval/`).
   Các phiên bản **không chép code**: mọi ý tưởng mới được thêm vào lõi dưới dạng **tuỳ chọn mặc định tắt**, nên bản đã nộp vẫn tái lập y nguyên.
2. **`experiments/`: mỗi lần thử là một phiên bản** (`configs/<id>.json`) với số liệu riêng (`results/<id>/`) và một bảng so sánh chung (`LEADERBOARD.md`).
3. **`submissions/`: bài nộp đóng băng.** Notebook nộp Subtask A được sinh từ bố cục `src/` cũ; không sửa lại sau khi nộp.

## Tuỳ chọn train (đặt `key=value` sau lệnh `python -m bzrl.methods.mappo setting phút out.pt seed`)

| Tuỳ chọn | Mặc định | Ý nghĩa | Phiên bản dùng |
|---|---|---|---|
| `past_fraction` | 0.25 | Tỉ lệ trận gặp phiên bản cũ của chính nó | mọi bản |
| `red_fraction` | (2/3, bố cục cũ) | Tỉ lệ learner cầm đỏ trong trận gặp bản cũ/bot | v03b, v05d |
| `bot_fraction`, `bot_names` | 0 | Tỉ lệ trận gặp bot/heuristic viết tay | v03, v04b, v05, v06, v08 |
| `end_bonus` | 0 | Thưởng cuối trận theo (quân mình còn − quân địch còn)/81 | v03, v04b, v05, v06, v08 |
| `reward_args` | dead −1, attack −0.02 | Phạt chết / tấn công | v03 (−2.5), v04b+ (−1.5) |
| `init` | — | Khởi tạo actor từ file TorchScript (critic học lại, `critic_warmup` vòng đầu chỉ train critic) | v04, v05, v06, v08 |
| `league`, `league_prob` | — / 0.5 | Danh sách file mô hình cố định làm đối thủ, xác suất chọn chúng trong trận gặp bản cũ | v04, v05, v06, v08 |
| `league_pfsp` | false | Chọn thành viên league mình thắng ít nhiều hơn | v05 |

## Định danh phiên bản

`vNN[a-z]_<algo>_<ý tưởng>`: `NN` tăng theo thời gian, chữ cái là biến thể cùng đợt (ví dụ `v08a_mappo_lg1`, `v08b_mappo_lg3`).
Trường `parent` trong config chỉ phiên bản mà nó sửa đổi từ đó, `changes` liệt kê đúng các khác biệt.

Trạng thái: `adopted` (đã nộp), `candidate` (ứng viên, làm đối chứng trong benchmark), `rejected`, `over_budget` (vượt 60 phút), `pool` (mô hình cũ làm đối thủ).

## Quy trình thêm một ý tưởng

1. Nếu cần code mới: thêm vào `bzrl/` như một tuỳ chọn **mặc định tắt**, chạy thử nhanh trên máy (`n_envs=4`, vài chục giây).
2. Tạo `experiments/configs/<id>.json` (chép từ phiên bản cha), ghi `summary`, `changes`, `commands`, `train_minutes_total`, `within_60min`.
3. `python experiments/run.py <id>`: train trên Kaggle GPU, rồi `benchmark.py` chạy ngay trong notebook, kết quả về `experiments/results/<id>/benchmark.json`.
4. `python experiments/leaderboard.py`: bảng so sánh cập nhật với mọi phiên bản và baseline.
5. Ghi `status` và `verdict` vào config, chạy lại `leaderboard.py`, commit config + results (+ `models/<id>/` nếu giữ trọng số).

## Benchmark chuẩn (`experiments/benchmark.py`)

- Mô hình cầm **đỏ** trên Hard (như Subtask B), 50 trận mỗi cặp, seed riêng 76_000_000 trở đi (không dùng seed chấm).
- Đối thủ: 3 bot (rush, hold3, retreat) + 5 heuristic + base policy (tuỳ chọn, chỉ tham khảo) + mọi phiên bản `adopted`/`candidate`
  (thêm `pool` với `--pool`), đấu cả hai phía.
- Điểm một cặp: S = 0.8 (W + 0.5 D) + 0.2 (kill% − death% + 100)/200.
- Lưu ý từ thí nghiệm: base policy yếu hơn nhiều so với mô hình học được (một bản sụp vẫn thắng base 100%), nên đối đầu với
  các phiên bản khác và heuristic phân biệt tốt hơn; kết quả giữa hai mô hình học được dao động mạnh theo seed (±10% với 30–50 trận).
