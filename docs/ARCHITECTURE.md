# Kiến trúc mã và quy trình thử nghiệm

## Ba lớp tách bạch

1. **`bzrl/`: mã lõi dùng chung.** Thuật toán (`methods/`), môi trường (`env/`), đối thủ không học (`baselines/`), đánh giá (`eval/`).
   Các phiên bản **không chép code**: mọi ý tưởng mới được thêm vào lõi dưới dạng **tuỳ chọn mặc định tắt**, nên bản đã nộp vẫn tái lập y nguyên.
2. **`experiments/`: cấu hình và số liệu của từng phiên bản.** Hai báo cáo tự sinh dùng chung cấu hình và số liệu đã lưu. [Leaderboard](../experiments/LEADERBOARD.md) · [Tiến trình](TIEN_TRINH_THI_NGHIEM.md)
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

`vNN[a-z]_<algo>_<ý tưởng>` là ID của các phiên bản chính. `x01a–c` thuộc nghiên cứu MAPPO + heuristic dùng code và giao thức riêng.

| Trường | Ý nghĩa |
|---|---|
| `line`, `order` | Dòng `mappo`, `vdn`, `qmix` hoặc `mappo_heuristic` và thứ tự duy nhất trong dòng. |
| `family` | Nhánh trình bày `value_based` cho VDN/QMIX, `policy_based` cho MAPPO, gồm cả x01. |
| `ladder_rank`, `ladder_role` | Bậc trình bày, dùng `null` ngoài mạch chính. Vai trò gồm `main`, `external_ref`, `failed`, `ablation`, `epilogue` và `outlier`. Mốc VDN τ=0,1 chiếm bậc 2 ở tài liệu và chưa có config. |
| `parent` | ID của phiên bản cung cấp ý tưởng hoặc đối chứng trước/sau. Có thể thuộc dòng khác. |
| `init_from` | ID cung cấp checkpoint khởi tạo. Dùng `null` khi train từ đầu hoặc không có thông tin về nguồn khởi tạo. Chuyển Easy → Hard và snapshot trong chính lần chạy được mô tả trong `changes`. |
| `problem`, `changes`, `verdict`, `next` | Vấn đề cần giải quyết, thay đổi đã thử, quyết định sau đánh giá và hướng tiếp theo. |
| `train_seeds` | Seed đã ghi nhận. Danh sách cho lượt train cùng pipeline, ánh xạ theo map cho nghiên cứu x01. |
| `compare` | Danh sách đối đầu. `vs` là ID đối thủ, `file` là đường dẫn JSON tính từ gốc repo, `cand_row` và `opp_row` trỏ tới hàng mô hình cầm đỏ và hàng đối thủ cầm đỏ. `note` ghi giao thức. Dùng JSON Pointer, với `~1` cho dấu gạch chéo trong tên hàng. Dùng `tệp.json#/…` nếu lượt đảo phe nằm ở tệp cùng thư mục. `opp_row: null` ghi nhận lượt một chiều. |

`adopted` là bản đã nộp, `candidate` là ứng viên, `rejected` là bản loại và `over_budget` là bản vượt 60 phút. `pool` giữ checkpoint cũ làm đối chứng. `ablation` ghi lượt đối chứng có chủ đích. `planned` ghi phương án chưa chạy và thời gian dự kiến.

## Quy trình thêm một ý tưởng

1. Nếu cần code mới: thêm vào `bzrl/` như một tuỳ chọn **mặc định tắt**, chạy thử nhanh trên máy (`n_envs=4`, vài chục giây).
2. Tạo `experiments/configs/<id>.json`, ghi dòng và thứ tự, ID bản trước, nguồn khởi tạo, vấn đề, thay đổi, lệnh và ngân sách.
3. `python experiments/run.py <id>`: train trên Kaggle GPU, rồi `benchmark.py` chạy ngay trong notebook, kết quả về `experiments/results/<id>/benchmark.json`.
4. Sau khi đo, ghi `compare`, `status`, `verdict` và `next` bằng kết quả đã lưu. Thiếu cặp đấu thì hiển thị “chưa đo”.
5. Chạy `python experiments/timeline.py` để sinh trang tổng quan và hai tiến trình theo family. Chạy `python experiments/leaderboard.py` để sinh bảng theo family, sắp bậc trước và `order` sau.

## Benchmark chuẩn (`experiments/benchmark.py`)

- Mô hình cầm **đỏ** trên Hard (như Subtask B), 50 trận mỗi cặp, seed riêng 76_000_000 trở đi (không dùng seed chấm).
- Đối thủ: 3 bot (rush, hold3, retreat) + 5 heuristic + base policy (tuỳ chọn, chỉ tham khảo) + mọi phiên bản `adopted`/`candidate`
  (thêm `pool` với `--pool`), đấu cả hai phía. Chọn đối chứng ablation bằng `--refs` tường minh. `run.py` dùng `benchmark_refs` của config cho v09, gồm cả khi thực thi phương án v09e sau này.
- Điểm một cặp: S = 0.8 (W + 0.5 D) + 0.2 (kill% − death% + 100)/200.
- Lưu ý từ thí nghiệm: base policy yếu hơn nhiều so với mô hình học được (một bản sụp vẫn thắng base 100%), nên đối đầu với
  các phiên bản khác và heuristic phân biệt tốt hơn; kết quả giữa hai mô hình học được dao động mạnh theo seed (±10% với 30–50 trận).
