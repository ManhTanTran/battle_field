# Ablation VDN–QMIX

Bốn lượt huấn luyện trên Kaggle Tesla T4. Các số liệu Hard trong bảng dùng cùng lịch đánh giá.

| Thuật toán | Seed | Kaggle slug | S heuristic | S bot | S base | Đỏ thắng v01 MAPPO | Đỏ thắng v02 VDN | Đỏ thắng QMIX đồng đội | Phút train | Bước env Easy / Hard | ms/bước |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VDN | 1 | [`bz-step-v09a-vdn-rerun-s1`](https://www.kaggle.com/code/tung12122006/bz-step-v09a-vdn-rerun-s1) | 0.804 | 0.836 | 0.948 | 4% | 38% | 90% | 50.11 | 1,257,472 / 1,959,936 | 0.93 |
| VDN | 2 | [`bz-step-v09b-vdn-rerun-s2`](https://www.kaggle.com/code/tung12122006/bz-step-v09b-vdn-rerun-s2) | 0.823 | 0.880 | 0.934 | 74% | 64% | 98% | 50.10 | 1,308,672 / 2,197,504 | 0.86 |
| QMIX | 1 | [`bz-step-v09c-qmix-s1`](https://www.kaggle.com/code/tung12122006/bz-step-v09c-qmix-s1) | 0.851 | 0.846 | 0.939 | 62% | 88% | 96% | 50.20 | 1,349,632 / 1,845,248 | 0.94 |
| QMIX | 2 | [`bz-step-v09d-qmix-s2`](https://www.kaggle.com/code/tung12122006/bz-step-v09d-qmix-s2) | 0.706 | 0.629 | 0.890 | 42% | 22% | 78% | 50.13 | 1,282,048 / 2,025,472 | 0.91 |

## Cách so sánh

- Cả hai thuật toán dùng cùng QNet và PQN, self-play với 25% trận dành cho bản cũ khi pool có checkpoint, cùng lịch Easy 20 phút → Hard 30 phút, `temperature=0.03` và `own_loss=1`. QNet của VDN đã có nhánh giá trị nhìn toàn bản đồ, nên một phần lợi thế dùng trạng thái toàn cục đã có trong đối chứng. Mixer QMIX được học cùng QNet và chuyển tiếp sang Hard. Policy xuất ra chỉ tính logits từ advantage cục bộ.
- `SelfPlay.step` lưu cờ `finished` của trận vừa chạy. QMIX cộng thưởng đã gồm Munchausen của các agent learner còn sống lúc chọn hành động, rồi ngắt bootstrap cấp đội khi `finished` bật. Một agent chết vẫn nhận thưởng của bước đó và mục tiêu đội tiếp tục cho các agent sống. Mask trước hành động loại agent chết từ bước trước và agent thuộc đối thủ. Nếu đội sau bước chuyển tiếp không có learner, giá trị bootstrap của đội đó bằng 0.
- Loss đội chia cho `size^team_power` giống VDN để phạt bình phương sai số trên quy mô số agent đang học. Thành phần loss riêng vẫn dùng λ-return từng agent. Chế độ `mixer="sum"` dùng tổng sai số từng agent của VDN, vì khi agent chết giữa trận, λ-return cấp đội trộn bằng phép cộng vẫn có thể khác tổng λ-return từng agent.
- Hard dùng 50 trận mỗi cặp với seed môi trường bắt đầu tại `76_000_000`. Mỗi phiên bản cầm đỏ trước 3 bot, 5 heuristic và base policy. Đấu với v01 MAPPO, v02 VDN và QMIX đồng đội ở cả hai phía. Đấu chéo bốn phiên bản tạo sáu cặp, mỗi cặp đổi bên một lần. Bảng Subtask A dùng seed chính thức, gồm E→E 20 trận, E→H 50 trận và H→H 50 trận trước random và base. Chọn checkpoint cuối hoặc trung bình riêng cho mỗi stage bằng ba bot trước các lượt đánh giá này.

## Diễn giải số liệu

Mỗi chênh lệch giữa hai thuật toán được so với chênh lệch tuyệt đối giữa hai seed của từng thuật toán.

| Chỉ số Hard | VDN TB | QMIX TB | QMIX − VDN | Δ seed VDN | Δ seed QMIX | Kết luận theo ngưỡng hai seed |
| --- | --- | --- | --- | --- | --- | --- |
| S heuristic | 0.813 | 0.778 | -0.035 | 0.019 | 0.145 | Không phân biệt được |
| S bot | 0.858 | 0.737 | -0.121 | 0.044 | 0.217 | Không phân biệt được |
| S base | 0.941 | 0.914 | -0.027 | 0.014 | 0.049 | Không phân biệt được |
| Đỏ thắng v01_mappo | 39.0% | 52.0% | 13.0 điểm % | 70.0 điểm % | 20.0 điểm % | Không phân biệt được |
| Đỏ thắng v02_vdn | 51.0% | 55.0% | 4.0 điểm % | 26.0 điểm % | 66.0 điểm % | Không phân biệt được |
| Đỏ thắng v00a_qmix | 94.0% | 87.0% | -7.0 điểm % | 8.0 điểm % | 18.0 điểm % | Không phân biệt được |

VDN trung bình **0.90 ms/bước**, QMIX **0.93 ms/bước**. Tỉ số QMIX/VDN là **1.034×** (+3.4%). Thời gian tính trên cả hai stage gồm tương tác môi trường, cập nhật trọng số và thời gian xuất policy.

VDN và QMIX mới dùng chung quy trình huấn luyện, nên chênh lệch giữa chúng ước lượng ảnh hưởng của thay đổi cách gộp và mục tiêu đội. Kết quả với QMIX đồng đội cho biết hiệu năng tương đối. Checkpoint đồng đội thiếu log huấn luyện để định lượng riêng ảnh hưởng của quy trình.

## Đấu chéo Hard

Mỗi cặp chơi 50 trận cho mỗi chiều. Hai cột thắng lấy theo đội cầm đỏ trong từng chiều.

| Mô hình A | Mô hình B | A đỏ thắng | B đỏ thắng | S khi A đỏ | S khi B đỏ |
| --- | --- | --- | --- | --- | --- |
| VDN seed 1 | VDN seed 2 | 58% | 68% | 0.568 | 0.651 |
| VDN seed 1 | QMIX seed 1 | 54% | 22% | 0.553 | 0.291 |
| VDN seed 1 | QMIX seed 2 | 24% | 44% | 0.280 | 0.451 |
| VDN seed 2 | QMIX seed 1 | 86% | 12% | 0.810 | 0.180 |
| VDN seed 2 | QMIX seed 2 | 90% | 18% | 0.839 | 0.224 |
| QMIX seed 1 | QMIX seed 2 | 42% | 42% | 0.433 | 0.435 |

Trong 400 trận VDN gặp QMIX, tính cả hai phía, VDN thắng **69.0%**, QMIX thắng **29.5%** và hòa **1.5%**. Đây là kết quả trực tiếp của bốn checkpoint. Phần so sánh theo ngưỡng hai seed ở trên dùng các đối thủ chung.

[Notebook đấu chéo](https://www.kaggle.com/code/tung12122006/bz-step-v09-cross)

## v09c gặp các bản MAPPO

Hard, 50 trận mỗi phía, seed bản đồ từ `77_000_000`, suy luận trên CPU. Thắng TB là trung bình tỉ lệ thắng của v09c ở hai phía, kèm khoảng Wilson 95%.

| Đối thủ | v09c đỏ thắng | v09c xanh thắng | Thắng TB | Kết luận |
| --- | --- | --- | --- | --- |
| v01 MAPPO đã nộp | 54% | 72% | 63% (53,2–71,8%) | v09c tốt hơn |
| v04b league 5 | 84% | 90% | 87% (79,0–92,2%) | v09c tốt hơn |
| v05c league 9 | 58% | 60% | 59% (49,2–68,1%) | Chưa phân biệt được |
| v08b league 3, trong 60 phút | 18% | 26% | 22% (15,0–31,1%) | v08b tốt hơn |

Đây là kết quả của một checkpoint. v09d cùng công thức, seed 2, cầm đỏ chỉ thắng v01 42% và thua 64% khi v01 cầm đỏ. [JSON 400 trận](../experiments/results/v09c_qmix_s1/vs_mappo.json)

## Subtask A

Tỉ lệ thắng khi cầm đỏ theo seed chính thức.

| Mô hình | E→E random | E→E base | E→H random | E→H base | H→H random | H→H base | Checkpoint Easy / Hard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VDN seed 1 | 100% | 75% | 100% | 80% | 100% | 100% | average / average |
| VDN seed 2 | 100% | 100% | 100% | 100% | 100% | 100% | final / average |
| QMIX seed 1 | 100% | 80% | 100% | 72% | 100% | 98% | final / final |
| QMIX seed 2 | 100% | 100% | 100% | 100% | 100% | 100% | average / average |

## QMIX seed 1 với `own_loss=0`

`v09e` dùng cùng seed, ngân sách Easy/Hard, lịch self-play và đối thủ như `v09c`. Thay đổi duy nhất trong lệnh train là `own_loss=0`. Mỗi stage vẫn chọn checkpoint bằng bot.

Kết quả dưới đây đo trên cùng bộ đối thủ. Một seed cho mỗi cấu hình chỉ cho thấy tác động trong cặp chạy này.

| Chỉ số Hard | v09c · own_loss=1 | v09e · own_loss=0 | Chênh lệch v09e − v09c |
| --- | --- | --- | --- |
| S heuristic | 0,851 | 0,045 | -0,805 |
| S bot | 0,846 | 0,000 | -0,846 |
| S base | 0,939 | 0,145 | -0,793 |
| Đỏ thắng v01_mappo | 62% | 0% | -62 điểm % |
| Xanh thắng v01_mappo | 62% | 0% | -62 điểm % |
| Đỏ thắng v02_vdn | 88% | 0% | -88 điểm % |
| Xanh thắng v02_vdn | 88% | 0% | -88 điểm % |
| Đỏ thắng v00a_qmix | 96% | 0% | -96 điểm % |
| Xanh thắng v00a_qmix | 90% | 0% | -90 điểm % |

Log cuối Easy và Hard của v09e ghi 0 quân bị hạ ở cả hai đội trong self-play và độ dài trung bình 500 lượt. Ở bước chọn checkpoint, bản cuối và bản trung bình đều thắng 0% trước bot trên cả Easy lẫn Hard, nên giữ bản cuối theo quy tắc hòa.

Số ms/bước đo toàn bộ quá trình huấn luyện. Trận kéo dài và nhiều agent còn sống thay đổi khối lượng tính toán, nên con số này không tách riêng chi phí tính loss.

| Lượt | Phút train | Bước Easy | Bước Hard | ms/bước | Checkpoint Easy / Hard |
| --- | --- | --- | --- | --- | --- |
| v09c_qmix_s1 | 50,20 | 1.349.632 | 1.845.248 | 0,943 | final / final |
| v09e_qmix_noown_s1 | 50,09 | 759.808 | 1.165.312 | 1,561 | final / final |

Subtask A, tỉ lệ thắng khi cầm đỏ

| Giai đoạn | Đối thủ | v09c | v09e |
| --- | --- | --- | --- |
| easy→easy | random | 100% | 55% |
| easy→easy | base | 80% | 0% |
| hard→hard | random | 100% | 54% |
| hard→hard | base | 98% | 0% |
| easy→hard | random | 100% | 50% |
| easy→hard | base | 72% | 0% |

[Notebook v09e](https://www.kaggle.com/code/tung12122006/bz-step-v09e-qmix-noown-s1) · [Kết quả gốc](../experiments/results/v09e_qmix_noown_s1/benchmark.json)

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
python experiments/run.py v09e_qmix_noown_s1
python experiments/leaderboard.py
```

`v09_cross` dùng output của bốn notebook huấn luyện. Mỗi lượt riêng lưu checkpoint đã chọn, `training.json`, `benchmark.json`, `results_A.json` và kết quả chọn checkpoint. Notebook nhúng mã hiện tại của nhánh và lấy trọng số đối thủ từ `main`.
