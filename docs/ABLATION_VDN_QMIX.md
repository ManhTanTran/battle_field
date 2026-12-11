# Ablation VDN–QMIX

Ngày 12/12/2026, Kaggle từ chối notebook đầu tiên vì tài khoản đã dùng hết quota GPU tuần 30 giờ. Ba notebook còn lại và notebook đấu chéo chưa được gửi. Dấu “—” chỉ số liệu chưa đo.

| Thuật toán | Seed | Kaggle slug | S heuristic | S bot | S base | Đỏ thắng v01 MAPPO | Đỏ thắng v02 VDN | Đỏ thắng QMIX đồng đội | Phút train | Bước env Easy / Hard |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| VDN | 1 | `bz-step-v09a-vdn-rerun-s1` | — | — | — | — | — | — | — | — / — |
| VDN | 2 | `bz-step-v09b-vdn-rerun-s2` | — | — | — | — | — | — | — | — / — |
| QMIX | 1 | `bz-step-v09c-qmix-s1` | — | — | — | — | — | — | — | — / — |
| QMIX | 2 | `bz-step-v09d-qmix-s2` | — | — | — | — | — | — | — | — / — |

## Cách so sánh

- Cả hai thuật toán dùng cùng QNet và PQN, self-play với 25% trận dành cho bản cũ khi pool có checkpoint, cùng lịch Easy 20 phút → Hard 30 phút, `temperature=0.03` và `own_loss=1`. QNet của VDN đã có nhánh giá trị nhìn toàn bản đồ, nên một phần lợi thế dùng trạng thái toàn cục đã có trong đối chứng. Mixer QMIX được học cùng QNet và chuyển tiếp sang Hard. Policy xuất ra chỉ tính logits từ advantage cục bộ.
- `SelfPlay.step` lưu cờ `finished` của trận vừa chạy. QMIX cộng thưởng đã gồm Munchausen của các agent learner còn sống lúc chọn hành động, rồi ngắt bootstrap cấp đội khi `finished` bật. Một agent chết vẫn nhận thưởng của bước đó và mục tiêu đội tiếp tục cho các agent sống. Mask trước hành động loại agent chết từ bước trước và agent thuộc đối thủ. Nếu đội sau bước chuyển tiếp không có learner, giá trị bootstrap của đội đó bằng 0.
- Loss đội chia cho `size^team_power` giống VDN để phạt bình phương sai số trên quy mô số agent đang học. Thành phần loss riêng vẫn dùng λ-return từng agent. Chế độ `mixer="sum"` dùng tổng sai số từng agent của VDN, vì khi agent chết giữa trận, λ-return cấp đội trộn bằng phép cộng vẫn có thể khác tổng λ-return từng agent.
- Hard dùng 50 trận mỗi cặp với seed môi trường bắt đầu tại `76_000_000`. Mỗi phiên bản cầm đỏ trước 3 bot, 5 heuristic và base policy. Đấu với v01 MAPPO, v02 VDN và QMIX đồng đội ở cả hai phía. Đấu chéo bốn phiên bản tạo sáu cặp, mỗi cặp đổi bên một lần. Bảng Subtask A dùng seed chính thức, gồm E→E 20 trận, E→H 50 trận và H→H 50 trận trước random và base. Chọn checkpoint cuối hoặc trung bình riêng cho mỗi stage bằng ba bot trước các lượt đánh giá này.

## Diễn giải số liệu

- Với mỗi điểm, lấy trung bình hai seed theo thuật toán. Ghi cả hai khoảng chênh nội nhóm `|s1 − s2|`. Chỉ gọi QMIX tốt hơn hoặc kém hơn trên một chỉ số khi trị tuyệt đối của chênh lệch giữa hai trung bình vượt cả hai chênh nội nhóm. Các trường hợp còn lại ghi “không phân biệt được”. Chưa có kết quả GPU để áp dụng tiêu chí này.
- Dùng thời gian train từ `training.json` và tổng bước Easy + Hard trong log cuối của mỗi stage. So giây trên một bước env của từng seed rồi lấy trung bình theo thuật toán. Tỉ lệ `(giây/bước QMIX ÷ giây/bước VDN − 1) × 100%` đo chênh lệch của cả lượt train, gồm tính mixer, tạo mục tiêu đội và phần thời gian môi trường. Chưa đo được tỷ lệ này trên GPU.
- Chênh lệch QMIX và VDN trong bốn lượt mới ước lượng ảnh hưởng của thay đổi cách gộp và mục tiêu đội khi quy trình huấn luyện giữ giống nhau. Kết quả đấu với checkpoint của đồng đội cho biết hiệu năng tương đối. Checkpoint đó không kèm log huấn luyện, nên chênh lệch còn lại chưa đủ để định lượng riêng ảnh hưởng của quy trình.

## Kiểm tra CPU

Smoke test Hard với ngân sách 0,3 phút, `n_envs=4` và 4 tiến trình môi trường trên Windows chạy một rollout, tương đương 128 bước môi trường. Vòng lặp hoàn thành rollout đã bắt đầu nên log làm tròn thời gian thành 0,4 phút. `official_eval.load_policy` nạp checkpoint và trả logits kích thước `(7, 21)` cho batch 7 quan sát.

`pytest -q --ignore=tests/test_measure.py` đạt 9 test và 4 subtest, gồm 5 test mới cho QMIX. `tests/test_measure.py` chạy riêng thành công và cho cùng kết quả đánh giá chính thức ở cả 4 trường hợp.

## Tái lập trên Kaggle

```text
python experiments/run.py v09a_vdn_rerun_s1
python experiments/run.py v09b_vdn_rerun_s2
python experiments/run.py v09c_qmix_s1
python experiments/run.py v09d_qmix_s2
python experiments/run.py v09_cross
python experiments/leaderboard.py
```

`v09_cross` dùng output của bốn notebook huấn luyện. Mỗi lượt riêng lưu checkpoint đã chọn, `training.json`, `benchmark.json`, `results_A.json` và kết quả chọn checkpoint. Notebook nhúng mã hiện tại của nhánh và lấy trọng số đối thủ từ `main`.
