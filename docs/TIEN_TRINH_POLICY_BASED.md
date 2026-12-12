# Tiến trình Policy-based

**Đây là thứ tự trình bày theo sức mạnh trong phạm vi dữ liệu đã đo.** Thứ tự thời gian và quan hệ kế thừa trọng số được mô tả riêng. Một số bậc là mốc chẩn đoán hoặc bản chính thức cùng công thức, với thứ tự sức mạnh chưa xác định.

Tự sinh bằng `python experiments/timeline.py`. [So sánh hai nhánh](TIEN_TRINH_THI_NGHIEM.md).

## Các bậc trình bày

Thắng TB tính bằng trung bình tỷ lệ thắng khi mô hình cầm đỏ và tỷ lệ thua khi đối thủ cầm đỏ. Trận hòa không được tính là thắng. KTC là Wilson 95% cho mỗi hướng hoặc cho tổng số trận khi hai hướng có cùng cỡ mẫu. KTC phản ánh số trận đánh giá, còn các lượt có thể dùng lại seed bản đồ. Độ dao động giữa các lần train cần nhiều seed train riêng.

Mức bằng chứng «có đối chứng» nói về kết quả của checkpoint trong giao thức đo chung. Giải thích nguyên nhân được giới hạn theo những yếu tố đã thay đổi trong từng lượt.

| Bậc | Phiên bản | Vấn đề bậc trước | Thay đổi | Kết quả so với bậc trước | Giải thích | Mức bằng chứng |
|---:|---|---|---|---|---|---|
| 1 | [`x01c_mappo_heur_mix`](../experiments/configs/x01c_mappo_heur_mix.json) | Cần mốc MAPPO dùng trộn heuristic và snapshot trong nghiên cứu riêng. | 50% heuristic, 50% snapshot self-play | Mốc đầu. Đối chiếu điều kiện H→H với v01 ở mục bên dưới. | Code, cấu hình train và giao thức của nghiên cứu riêng khác mạch MAPPO self-play. | phù hợp với số liệu |
| 2 | [`v00c_mappo_chain_run2`](../experiments/configs/v00c_mappo_chain_run2.json) | Mốc x01c chưa thiết lập được cầu nối sang self-play của mạch chính. | Easy 20 phút → Hard 30 phút; hạ LR (0,3 → 0,1 lần) và entropy (0,004 → 0,002) khi sang Hard | `x01c_mappo_heur_mix`: chưa đo | v00c thử dùng lại checkpoint Easy và giảm LR, entropy khi sang Hard. [README nhánh MAPPO](https://github.com/ManhTanTran/battle_field/blob/6f421bf/README.md) | giả thuyết |
| 3 | [`v01_mappo`](../experiments/configs/v01_mappo.json) | v00c thua bản train riêng cũ trong đấu chéo Hard. | Quay về công thức train riêng của v00a | Đối đầu v00c: chưa đo. Nguồn cũ ghi v00a thắng v00c bản cuối khoảng 79% trên 80 trận; số từng phía và Wilson: chưa đo. [README nhánh MAPPO](https://github.com/ManhTanTran/battle_field/blob/6f421bf/README.md) | Quay về công thức v00a. Kết quả của v00a chỉ giải thích lựa chọn công thức cho v01. | phù hợp với số liệu |
| 4 | [`v04a_mappo_league_plain`](../experiments/configs/v04a_mappo_league_plain.json) | v01 chỉ gặp self-play và bản cũ của chính lần train. | init=v01, league=5, league_prob=0.5 | đỏ thắng 62% (31/50, KTC 48,15%–74,14%), hòa 0/50, đối thủ đỏ thắng 32% (16/50, KTC 20,76%–45,81%), hòa 0/50, mô hình xanh thắng 68% (34/50, KTC 54,19%–79,24%), **thắng TB 65% (65/100, KTC 55,25%–73,64%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v04a_mappo_league_plain/giai_dau.json) | Checkpoint sau league đấu tốt hơn v01 trong giao thức này. v04a có thêm khoảng 35 phút train nên chưa tách được tác động riêng của league. | phù hợp với số liệu |
| 5 | [`v04b_mappo_league`](../experiments/configs/v04b_mappo_league.json) | v04a mất nhiều quân trước base. | bot_fraction=0.1, end_bonus=1, dead_penalty=-1.5 | đỏ thắng 60% (12/20, KTC 38,66%–78,12%), hòa 0/20, đối thủ đỏ thắng 25% (5/20, KTC 11,19%–46,87%), hòa 0/20, mô hình xanh thắng 75% (15/20, KTC 53,13%–88,81%), **thắng TB 67,5% (27/40, KTC 52,02%–79,92%) (Tốt hơn)**. [Đấu chéo cục bộ](../experiments/results/v04b_mappo_league/local/cheo_ba.json) · [Lượt đảo phe](../experiments/results/v04b_mappo_league/local/cheo_a.json) | Thêm bot, thưởng giữ quân và đổi phạt chết trong cùng lượt. Đối đầu và S base tăng; S heuristic giảm từ 0,923 xuống 0,918. Chưa tách đóng góp từng thay đổi. | có đối chứng |
| 6 | [`v05c_mappo_league2`](../experiments/configs/v05c_mappo_league2.json) | v04b còn yếu trước một số checkpoint cũ. | init=v04b, league=9, league_pfsp=true, league_prob=0.6 | đỏ thắng 94% (47/50, KTC 83,78%–97,94%), hòa 0/50, đối thủ đỏ thắng 14% (7/50, KTC 6,95%–26,19%), hòa 2/50, mô hình xanh thắng 82% (41/50, KTC 69,2%–90,23%), **thắng TB 88% (88/100, KTC 80,19%–93%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v05c_mappo_league2/giai_dau.json) | League 9 thành viên và PFSP đi cùng thêm thời gian train. Checkpoint mạnh nhất trong mạch chính MAPPO; 125,3 phút vượt ngân sách. | phù hợp với số liệu |

## Đối chiếu x01c và v01 qua Staff Base

Seed H→H của x01c và v01 lần lượt là `20261216` và `20261216`. SHA-256 Staff Base của x01c là `fcf3a1a02b07054f3dde45f1ff21887442bd78f248efb16cdea4a938a5d7c195`; SHA-256 của v01 là `chưa có`. So sánh x01c với v01 chưa đủ điều kiện. Riêng x01c thắng 40% (20/50, KTC 27,61%–53,82%) khi cầm đỏ trước Staff Base. Hai pipeline còn khác code và cấu hình train, nên tỷ lệ thắng không cô lập tác động của loại đối thủ. [H→H x01c](../experiments/results/mappo_heuristic_study/mix_50_50/official.json) · [H→H v01](../experiments/results/v01_mappo/results_A.json)

## Trước và sau giai đoạn league

Mỗi cặp so checkpoint `/hard_avg` sau league với `/s1` ngay trước league, trong cùng lượt huấn luyện. Phép đo ghi nhận tổng thay đổi sau giai đoạn này, gồm cả thời gian train thêm.

| Phiên bản | Sau league cầm đỏ thắng | s1 cầm đỏ thắng | Sau league cầm xanh thắng | Thắng TB | Nguồn |
|---|---|---|---|---|---|
| `v06a_mappo_l60_30_15` | 58% (29/50, KTC 44,23%–70,62%) | 44% (22/50, KTC 31,16%–57,69%) | 54% (27/50, KTC 40,4%–67,03%) | **thắng TB 56% (56/100, KTC 46,23%–65,33%) (Chưa phân biệt được)** | [Giải cùng lần chạy](../experiments/results/v06a_mappo_l60_30_15/giai_dau.json) |
| `v06b_mappo_l60_25_20` | 18% (9/50, KTC 9,77%–30,8%) | 82% (41/50, KTC 69,2%–90,23%) | 16% (8/50, KTC 8,34%–28,51%) | **thắng TB 17% (17/100, KTC 10,89%–25,55%) (Kém hơn)** | [Giải cùng lần chạy](../experiments/results/v06b_mappo_l60_25_20/giai_dau.json) |
| `v08a_mappo_lg1` | 32,5% (13/40, KTC 20,08%–47,98%) | 75% (30/40, KTC 59,81%–85,81%) | 25% (10/40, KTC 14,19%–40,19%) | **thắng TB 28,75% (23/80, KTC 19,99%–39,46%) (Kém hơn)** | [Giải cùng lần chạy](../experiments/results/v08a_mappo_lg1/giai_dau.json) |
| `v08b_mappo_lg3` | 85% (34/40, KTC 70,93%–92,94%) | 15% (6/40, KTC 7,06%–29,07%) | 85% (34/40, KTC 70,93%–92,94%) | **thắng TB 85% (68/80, KTC 75,59%–91,21%) (Tốt hơn)** | [Giải cùng lần chạy](../experiments/results/v08b_mappo_lg3/giai_dau.json) |

## Ứng viên và các hướng đã loại

v08b là ứng viên sau mạch chính. Giải cũ và lượt T4 trước v01 được giữ riêng. v08a/v08b từng đấu với `s1a`: SHA-256 của checkpoint lưu cục bộ khớp `s1.pt` sau 30 phút đầu của v06a. Chưa đo đối đầu với v06a bản cuối. [Log v06a](../experiments/results/v06a_mappo_l60_30_15/kaggle_log.txt) · [Log v08b](../experiments/results/v08b_mappo_lg3/kaggle_log.txt)

- `v08a_mappo_lg1` trước `s1a`: đỏ thắng 32,5% (13/40, KTC 20,08%–47,98%), s1a đỏ thắng 65% (26/40, KTC 49,51%–77,87%), **thắng TB 33,75% (27/80, KTC 24,35%–44,64%) (Kém hơn)**. [Giải đấu cũ](../experiments/results/v08a_mappo_lg1/giai_dau.json)
- `v08b_mappo_lg3` trước `s1a`: đỏ thắng 95% (38/40, KTC 83,5%–98,62%), s1a đỏ thắng 5% (2/40, KTC 1,38%–16,5%), **thắng TB 95% (76/80, KTC 87,84%–98,04%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v08b_mappo_lg3/giai_dau.json)


## MAPPO train với heuristic — đánh giá Hard

Cả ba bản train Hard khoảng 30 phút từ đầu với seed `456`. Đối thủ đánh giá là cùng checkpoint Staff Base.
Bộ chính thức gồm 50 trận cầm đỏ, seed đầu `20261216`. Bộ bổ sung gồm 25 seed kế tiếp, mỗi seed chơi cả hai phía.
Tỷ lệ quân sống tính trên toàn bộ trận. Điểm bằng tỷ lệ thắng cộng nửa tỷ lệ hòa.

| Cấu hình | Bộ đánh giá | Thắng / hòa / thua (trận) | Win rate | Quân sống | Điểm |
|---|---|---:|---:|---:|---:|
| Heuristic cố định, tắt mask | [Chính thức](../experiments/results/mappo_heuristic_study/fixed/official.json) | 17 / 31 / 2 | 34.0% | 98.37% | 0.650 |
| Heuristic cố định, tắt mask | [Bổ sung](../experiments/results/mappo_heuristic_study/fixed/held_out_episodes.csv) | 16 / 30 / 4 | 32.0% | 98.84% | 0.620 |
| Heuristic cố định, bật mask | [Chính thức](../experiments/results/mappo_heuristic_study/fixed_mask/official.json) | 7 / 29 / 14 | 14.0% | 96.44% | 0.430 |
| Heuristic cố định, bật mask | [Bổ sung](../experiments/results/mappo_heuristic_study/fixed_mask/held_out_episodes.csv) | 4 / 29 / 17 | 8.0% | 98.47% | 0.370 |
| 50% heuristic, 50% snapshot self-play | [Chính thức](../experiments/results/mappo_heuristic_study/mix_50_50/official.json) | 20 / 1 / 29 | 40.0% | 9.21% | 0.410 |
| 50% heuristic, 50% snapshot self-play | [Bổ sung](../experiments/results/mappo_heuristic_study/mix_50_50/held_out_episodes.csv) | 14 / 1 / 35 | 28.0% | 8.91% | 0.290 |

[Kết quả Easy, phân tích theo seed và checkpoint](../experiments/results/mappo_heuristic_study/README.md).

Các hướng v03a/b, v05d, v06a/b, v07a/b và v08a được giữ để đối chiếu. Chưa đo trực tiếp v03b–v03a và v07b–v07a.

**Ngoại lệ v00a.** Cùng công thức với v01, v00a thắng 24/30 khi cầm xanh trước v01. Chiều v00a cầm đỏ: chưa đo ở lượt này. [Giải đấu một chiều](../experiments/results/v05c_mappo_league2/cheo.json)

## Giới hạn và kiểm chứng phụ

- Thời gian train khác nhau: v01 55,3 phút, v04a/b 90,3 phút và v05c 125,3 phút. Chưa có đối chứng train thêm cùng thời gian mà không dùng league. v04b thay nhiều yếu tố cùng lúc.
- Đa số phiên bản có một seed train. v08b có một seed, dùng các checkpoint league train ngoài notebook và chỉ thắng v00b 2/30 khi cầm đỏ. [Đấu chéo v08b](../experiments/results/v08b_mappo_lg3/cheo.json)
- Lanchester là kiểm chứng phụ. Bốn mô hình thắng 600/600 khi cầm đỏ trước ba preset nội bộ trong commit `c72353d`. Chưa xác nhận ai viết preset hoặc chúng có tương ứng với heuristic của đồng đội. [Mã preset](../bzrl/baselines/lanchester.py) · [Báo cáo CPU và T4](../experiments/results/lanchester_check/lanchester.md)

## Chi tiết từng phiên bản

Bảng chi tiết đối chiếu theo `parent` và mốc đã nộp của family. S heuristic và S base có nguồn riêng. Chỉ so S giữa các lượt dùng cùng giao thức.

| Version | Vấn đề bản trước | Thay đổi | So với parent | So với v01_mappo | S heuristic | S base | Phút train | Kết luận | Hướng tiếp theo |
|---|---|---|---|---|---|---|---:|---|---|
| [`x01c_mappo_heur_mix`](../experiments/configs/x01c_mappo_heur_mix.json) · 1 seed mỗi map: easy 123, hard 456 | Bản fixed chỉ gặp một đối thủ trong train. | 50% heuristic, 50% snapshot self-play | `x01a_mappo_heur_fixed`: chưa đo · Điểm thắng + ½ hòa trước Staff Base: 0.29 so với 0.62. [50 trận bổ sung mỗi checkpoint, đổi phe](../experiments/results/mappo_heuristic_study/mix_50_50/vs_fixed_held_out.json) | chưa đo | chưa đo | chưa đo | 54.85 | **Ablation**. Điểm Hard chính thức và bổ sung giảm so với fixed trước Staff Base. | Đối chiếu riêng mức hạ quân và mất quân trước khi đổi tỷ lệ trộn. |
| [`v00c_mappo_chain_run2`](../experiments/configs/v00c_mappo_chain_run2.json) · 1 seed train: 1 | Bản nối tiếp đầu tiên kéo dài trận gặp base. | Easy 20 phút → Hard 30 phút; hạ LR (0,3 → 0,1 lần) và entropy (0,004 → 0,002) khi sang Hard | `v00b_mappo_chain_run1`: chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | **Đối chứng cũ**. Giữ làm đối thủ. Nhánh MAPPO ghi v00a thắng khoảng 79% trước bản cuối và 90% trước bản trung bình của v00c qua 80 trận mỗi cặp. | Quay về công thức train riêng ở v01. |
| [`v01_mappo`](../experiments/configs/v01_mappo.json) · 1 seed train: 1 | v00c thua v00a khoảng 79% số trận đối đầu dù điểm gặp base cao. | Quay về công thức train riêng của v00a | `v00c_mappo_chain_run2`: chưa đo | Mốc đã nộp | 0.912 [Bộ 5 heuristic](../experiments/results/v01_mappo/heuristic_50.json) | 0.973 [Subtask A](../experiments/results/v01_mappo/results_A.json) | 55.3 | **Đã nộp**. Bản nộp Subtask A (policy-based) và policy đề cử Subtask B.<br>`v00a_mappo_hard35_old`: đỏ thắng 20% (6/30, KTC 9,51%–37,31%), hòa 0/30, đảo phe và thắng TB: chưa đo. [Chỉ có lượt v01 cầm đỏ trong phép đo này](../experiments/results/v05c_mappo_league2/cheo.json) | Giữ v01 làm mốc; thử bot (v03a), league (v04a) và nhiều seed song song (v07a). |
| [`v04a_mappo_league_plain`](../experiments/configs/v04a_mappo_league_plain.json) · 1 seed train: 1 | Cần đối thủ đa dạng hơn checkpoint của chính lần train v01. | init=v01, league=5, league_prob=0.5 | `v01_mappo`: đỏ thắng 62% (31/50, KTC 48,15%–74,14%), hòa 0/50, đối thủ đỏ thắng 32% (16/50, KTC 20,76%–45,81%), hòa 0/50, mô hình xanh thắng 68% (34/50, KTC 54,19%–79,24%), **thắng TB 65% (65/100, KTC 55,25%–73,64%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v04a_mappo_league_plain/giai_dau.json) | Xem cột parent | 0.923 [Giải riêng](../experiments/results/v04a_mappo_league_plain/giai_dau.json) | 0.951 [Giải riêng](../experiments/results/v04a_mappo_league_plain/giai_dau.json) | 90.3 | **Vượt 60 phút**. Đối đầu v01 tốt hơn trong lượt đã đo; v04b thắng đối đầu nhưng S heuristic của v04a cao hơn. | Thêm bot và thưởng giữ quân ở v04b. |
| [`v04b_mappo_league`](../experiments/configs/v04b_mappo_league.json) · 1 seed train: 1 | v04a để mất nhiều quân trước base; cần thử thưởng giữ quân. | bot_fraction=0.1, end_bonus=1, dead_penalty=-1.5 | `v04a_mappo_league_plain`: đỏ thắng 60% (12/20, KTC 38,66%–78,12%), hòa 0/20, đối thủ đỏ thắng 25% (5/20, KTC 11,19%–46,87%), hòa 0/20, mô hình xanh thắng 75% (15/20, KTC 53,13%–88,81%), **thắng TB 67,5% (27/40, KTC 52,02%–79,92%) (Tốt hơn)**. [Đấu chéo cục bộ](../experiments/results/v04b_mappo_league/local/cheo_ba.json) · [Lượt đảo phe](../experiments/results/v04b_mappo_league/local/cheo_a.json) | đỏ thắng 84% (42/50, KTC 71,49%–91,66%), hòa 0/50, đối thủ đỏ thắng 18% (9/50, KTC 9,77%–30,8%), hòa 0/50, mô hình xanh thắng 82% (41/50, KTC 69,2%–90,23%), **thắng TB 83% (83/100, KTC 74,45%–89,11%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v04b_mappo_league/giai_dau.json) | 0.918 [Giải riêng](../experiments/results/v04b_mappo_league/giai_dau.json) | 0.966 [Giải riêng](../experiments/results/v04b_mappo_league/giai_dau.json) | 90.3 | **Vượt 60 phút**. Hơn v04a ở đối đầu (20 trận mỗi phía) và S base (0,966 so với 0,951). S heuristic thấp hơn v04a (0,918 so với 0,923). | Mở rộng league thành 9 đối thủ ở v05c và đưa pipeline về 60 phút ở v06. |
| [`v05c_mappo_league2`](../experiments/configs/v05c_mappo_league2.json) · 1 seed train: 1 | v04b còn yếu trước một số checkpoint cũ và lấy mẫu league cố định. | init=v04b, league=9, league_pfsp=true, league_prob=0.6 | `v04b_mappo_league`: đỏ thắng 94% (47/50, KTC 83,78%–97,94%), hòa 0/50, đối thủ đỏ thắng 14% (7/50, KTC 6,95%–26,19%), hòa 2/50, mô hình xanh thắng 82% (41/50, KTC 69,2%–90,23%), **thắng TB 88% (88/100, KTC 80,19%–93%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v05c_mappo_league2/giai_dau.json) | đỏ thắng 94% (47/50, KTC 83,78%–97,94%), hòa 0/50, đối thủ đỏ thắng 6% (3/50, KTC 2,06%–16,22%), hòa 1/50, mô hình xanh thắng 92% (46/50, KTC 81,16%–96,85%), **thắng TB 93% (93/100, KTC 86,25%–96,57%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v05c_mappo_league2/giai_dau.json) | 0.928 [Giải riêng](../experiments/results/v05c_mappo_league2/giai_dau.json) | 0.924 [Giải riêng](../experiments/results/v05c_mappo_league2/giai_dau.json) | 125.3 | **Vượt 60 phút**. Mạnh nhất trong chuỗi đối đầu nội bộ đã đo, vượt giờ. Thắng v04b 94% khi đỏ, thắng 82% khi xanh (v04b thắng lại 14%, hòa 4%). Mất 75,7% quân trước base trong giải riêng. | Thử đổi tỷ lệ phe với v05d song song; rút thời gian với v06. |
| [`v00a_mappo_hard35_old`](../experiments/configs/v00a_mappo_hard35_old.json) · 1 seed train: 1 | Cần một mốc self-play Hard. | Hard 35 phút và Easy 20 phút, huấn luyện riêng từ đầu | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | **Đối chứng cũ**. Mô hình phát triển cũ, chỉ dùng làm đối thủ đánh giá / thành viên league. | Thử chuyển trọng số Easy sang Hard ở v00b. |
| [`x01a_mappo_heur_fixed`](../experiments/configs/x01a_mappo_heur_fixed.json) · 1 seed mỗi map: easy 123, hard 456 | Cần mốc cho nghiên cứu train với heuristic trong code riêng. | Heuristic cố định, tắt mask | chưa đo | chưa đo | chưa đo | chưa đo | 54.85 | **Ablation**. Mốc ablation của nghiên cứu song song. | Dùng làm đối chứng cho bật mask và trộn đối thủ. |
| [`v00b_mappo_chain_run1`](../experiments/configs/v00b_mappo_chain_run1.json) · 1 seed train: 1 | Hai lần train riêng không tái sử dụng policy Easy. | Easy 20 phút → Hard 30 phút từ chính checkpoint Easy; giữ lịch LR và entropy | `v00a_mappo_hard35_old`: chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | **Đối chứng cũ**. Giữ làm đối thủ. Trước base Hard, bản cuối thắng 100% nhưng chỉ hạ khoảng 58–62% quân địch nếu tính cả bản trung bình (README nhánh MAPPO). | Giảm LR và entropy giai đoạn Hard ở v00c. |
| [`x01b_mappo_heur_mask`](../experiments/configs/x01b_mappo_heur_mask.json) · 1 seed mỗi map: easy 123, hard 456 | Bản fixed chưa thử giới hạn hành động bằng mask. | Heuristic cố định, bật mask | `x01a_mappo_heur_fixed`: chưa đo · Điểm thắng + ½ hòa trước Staff Base: 0.37 so với 0.62. [50 trận bổ sung mỗi checkpoint, đổi phe](../experiments/results/mappo_heuristic_study/fixed_mask/vs_fixed_held_out.json) | chưa đo | chưa đo | chưa đo | 54.87 | **Ablation**. Điểm Hard bổ sung giảm so với fixed trước Staff Base. | Giữ fixed làm mốc Hard; phân tích riêng theo map. |
| [`v03a_mappo_bots`](../experiments/configs/v03a_mappo_bots.json) · 1 seed train: 1 | Cần đa dạng hóa đối thủ khi train v01. | bot_fraction=0.2, end_bonus=2, dead_penalty=-2.5 | `v01_mappo`: đỏ thắng 0% (0/50, KTC 0%–7,13%), hòa 0/50, đối thủ đỏ thắng 100% (50/50, KTC 92,87%–100%), hòa 0/50, mô hình xanh thắng 0% (0/50, KTC 0%–7,13%), **thắng TB 0% (0/100, KTC 0%–3,7%) (Kém hơn)**. [Giải đấu cũ](../experiments/results/v03a_mappo_bots/giai_dau.json) | Xem cột parent | 0.685 [Giải riêng](../experiments/results/v03a_mappo_bots/giai_dau.json) | 0.950 [Giải riêng](../experiments/results/v03a_mappo_bots/giai_dau.json) | 35 | **Loại**. Yếu khi cầm đỏ (chỉ cầm đỏ ~1/3 số trận); thua v01 100%. | Tăng tỷ lệ learner cầm đỏ trong các trận bot/bản cũ ở v03b. |
| [`v03b_mappo_bots_red`](../experiments/configs/v03b_mappo_bots_red.json) · 1 seed train: 1 | v03a yếu khi đánh giá cầm đỏ và thua v01. | red_fraction=0.9 | `v03a_mappo_bots`: chưa đo | đỏ thắng 0% (0/50, KTC 0%–7,13%), hòa 0/50, đối thủ đỏ thắng 100% (50/50, KTC 92,87%–100%), hòa 0/50, mô hình xanh thắng 0% (0/50, KTC 0%–7,13%), **thắng TB 0% (0/100, KTC 0%–3,7%) (Kém hơn)**. [Giải đấu cũ](../experiments/results/v03b_mappo_bots_red/giai_dau.json) | 0.927 [Giải riêng](../experiments/results/v03b_mappo_bots_red/giai_dau.json) | 0.987 [Giải riêng](../experiments/results/v03b_mappo_bots_red/giai_dau.json) | 35 | **Loại**. Điểm trước bot viết tay và base cao hơn v03a trong hai giải dùng cùng giao thức; chưa có đấu trực tiếp v03a. Thua v01 cả 100 trận. | Thử league cố định từ v01 ở nhánh v04. |
| [`v05d_mappo_league2_red`](../experiments/configs/v05d_mappo_league2_red.json) · 1 seed train: 1 | v05c chưa tách ảnh hưởng của tỷ lệ learner cầm đỏ. | red_fraction=0.8 | `v05c_mappo_league2`: đỏ thắng 27,5% (11/40, KTC 16,11%–42,83%), hòa 0/40, đối thủ đỏ thắng 67,5% (27/40, KTC 52,02%–79,92%), hòa 1/40, mô hình xanh thắng 30% (12/40, KTC 18,07%–45,43%), **thắng TB 28,75% (23/80, KTC 19,99%–39,46%) (Kém hơn)**. [Đấu chéo cục bộ](../experiments/results/v05c_mappo_league2/local/cheo_cd.json) | đỏ thắng 74% (37/50, KTC 60,45%–84,13%), hòa 2/50, đối thủ đỏ thắng 26% (13/50, KTC 15,87%–39,55%), hòa 0/50, mô hình xanh thắng 74% (37/50, KTC 60,45%–84,13%), **thắng TB 74% (74/100, KTC 64,63%–81,6%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v05d_mappo_league2_red/giai_dau.json) | 0.927 [Giải riêng](../experiments/results/v05d_mappo_league2_red/giai_dau.json) | 0.926 [Giải riêng](../experiments/results/v05d_mappo_league2_red/giai_dau.json) | 125.3 | **Loại**. Train song song từ v04b. Trong đấu chéo với v05c, v05d thắng 27,5% khi đỏ và 30% khi xanh. Trước v00a chỉ thắng 7,5% khi đỏ trong lượt cục bộ. | Giữ v05c làm đối chứng, ưu tiên ngân sách ở v06. |
| [`v06a_mappo_l60_30_15`](../experiments/configs/v06a_mappo_l60_30_15.json) · 1 seed train: 1 | v04b vượt giới hạn 60 phút và dùng trọng số từ lần khác. | trong 60 phút, league = snapshot của chính nó | `v04b_mappo_league`: đỏ thắng 54% (27/50, KTC 40,4%–67,03%), hòa 1/50, đối thủ đỏ thắng 34% (17/50, KTC 22,44%–47,85%), hòa 0/50, mô hình xanh thắng 66% (33/50, KTC 52,15%–77,56%), **thắng TB 60% (60/100, KTC 50,2%–69,06%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v06a_mappo_l60_30_15/giai_dau.json) | đỏ thắng 86% (43/50, KTC 73,81%–93,05%), hòa 0/50, đối thủ đỏ thắng 20% (10/50, KTC 11,24%–33,04%), hòa 0/50, mô hình xanh thắng 80% (40/50, KTC 66,96%–88,76%), **thắng TB 83% (83/100, KTC 74,45%–89,11%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v06a_mappo_l60_30_15/giai_dau.json) | 0.894 [Giải riêng](../experiments/results/v06a_mappo_l60_30_15/giai_dau.json) | 0.971 [Giải riêng](../experiments/results/v06a_mappo_l60_30_15/giai_dau.json) | 60 | **Loại**. Bản trung bình thắng v04b 60% gộp hai phía. So với snapshot s1 cùng lượt, bản trung bình thắng 58% khi đỏ và 54% khi xanh. | Thử thay snapshot bằng 1 hoặc 3 mô hình cũ ở v08a/b. |
| [`v06b_mappo_l60_25_20`](../experiments/configs/v06b_mappo_l60_25_20.json) · 1 seed train: 1 | Cần đo phương án dành nhiều phút hơn cho league trong 60 phút. | trong 60 phút, league = snapshot của chính nó | `v04b_mappo_league`: đỏ thắng 32% (16/50, KTC 20,76%–45,81%), hòa 1/50, đối thủ đỏ thắng 70% (35/50, KTC 56,25%–80,9%), hòa 0/50, mô hình xanh thắng 30% (15/50, KTC 19,1%–43,75%), **thắng TB 31% (31/100, KTC 22,78%–40,63%) (Kém hơn)**. [Giải đấu cũ](../experiments/results/v06b_mappo_l60_25_20/giai_dau.json) | đỏ thắng 28% (14/50, KTC 17,47%–41,67%), hòa 0/50, đối thủ đỏ thắng 78% (39/50, KTC 64,76%–87,25%), hòa 0/50, mô hình xanh thắng 22% (11/50, KTC 12,75%–35,24%), **thắng TB 25% (25/100, KTC 17,55%–34,3%) (Kém hơn)**. [Giải đấu cũ](../experiments/results/v06b_mappo_l60_25_20/giai_dau.json) | 0.915 [Giải riêng](../experiments/results/v06b_mappo_l60_25_20/giai_dau.json) | 0.968 [Giải riêng](../experiments/results/v06b_mappo_l60_25_20/giai_dau.json) | 60 | **Loại**. Bản trung bình chỉ thắng v04b 31% gộp. Snapshot s1 cầm đỏ thắng bản cuối 84% và thắng bản trung bình 82%. | Dùng lịch 30 + 15 phút của v06a làm mốc cho v08. |
| [`v07a_mappo_pop2`](../experiments/configs/v07a_mappo_pop2.json) · 2 seed train: 1, 2 | Một lượt v01 chưa phản ánh độ biến động theo seed. | Chạy 2 lượt Hard song song, mỗi lượt 40 phút | `v01_mappo`: đỏ thắng 56,67% (17/30, KTC 39,2%–72,62%), hòa 0/30, đối thủ đỏ thắng 43,33% (13/30, KTC 27,38%–60,8%), hòa 0/30, mô hình xanh thắng 56,67% (17/30, KTC 39,2%–72,62%), **thắng TB 56,67% (34/60, KTC 44,1%–68,43%) (Chưa phân biệt được)**. [Giải đấu cũ](../experiments/results/v07a_mappo_pop2/giai_dau.json) | Xem cột parent | 0.917 [Giải riêng](../experiments/results/v07a_mappo_pop2/giai_dau.json) | 0.979 [Giải riêng](../experiments/results/v07a_mappo_pop2/giai_dau.json) | 40 | **Loại**. Điểm đối đầu với v01 chưa phân biệt được ở 30 trận mỗi phía. Hai lượt chia sẻ 4 CPU. | Tăng từ 2 lên 3 lượt song song ở v07b. |
| [`v07b_mappo_pop3`](../experiments/configs/v07b_mappo_pop3.json) · 3 seed train: 1, 2, 3 | Chưa rõ tăng số seed song song có tìm được checkpoint mạnh hơn. | Chạy 3 lượt Hard song song, mỗi lượt 40 phút | `v07a_mappo_pop2`: chưa đo | đỏ thắng 6,67% (2/30, KTC 1,85%–21,32%), hòa 0/30, đối thủ đỏ thắng 96,67% (29/30, KTC 83,33%–99,41%), hòa 0/30, mô hình xanh thắng 3,33% (1/30, KTC 0,59%–16,67%), **thắng TB 5% (3/60, KTC 1,71%–13,7%) (Kém hơn)**. [Giải đấu cũ](../experiments/results/v07b_mappo_pop3/giai_dau.json) | 0.910 [Giải riêng](../experiments/results/v07b_mappo_pop3/giai_dau.json) | 0.961 [Giải riêng](../experiments/results/v07b_mappo_pop3/giai_dau.json) | 40 | **Loại**. Không có đấu trực tiếp với v07a. Bản được ghi trong bảng thắng v01 5% gộp; một checkpoint có S heuristic khoảng 0,12 dù vẫn thắng base 100%. | Ưu tiên track league một lần chạy ở v08. |
| [`v08a_mappo_lg1`](../experiments/configs/v08a_mappo_lg1.json) · 1 seed train: 1 | League snapshot của v06a chỉ cải thiện ít so với s1. | league = 1 mô hình cũ | `v06a_mappo_l60_30_15`: chưa đo | đỏ thắng 47,5% (19/40, KTC 32,94%–62,5%), hòa 0/40, đối thủ đỏ thắng 55% (22/40, KTC 39,83%–69,29%), hòa 2/40, mô hình xanh thắng 40% (16/40, KTC 26,35%–55,4%), **thắng TB 43,75% (35/80, KTC 33,41%–54,66%) (Chưa phân biệt được)**. [Giải đấu cũ](../experiments/results/v08a_mappo_lg1/giai_dau.json) | 0.888 [Giải riêng](../experiments/results/v08a_mappo_lg1/giai_dau.json) | 0.936 [Giải riêng](../experiments/results/v08a_mappo_lg1/giai_dau.json) | 60 | **Loại**. Bản trung bình thua snapshot s1 trong cùng lượt, chưa có đối đầu với v06a bản cuối. | Đối chiếu nhánh dùng 3 đối thủ league ở v08b. |
| [`v08b_mappo_lg3`](../experiments/configs/v08b_mappo_lg3.json) · 1 seed train: 1 | Cần đa dạng đối thủ league trong 60 phút. | league = 3 mô hình cũ | `v06a_mappo_l60_30_15`: chưa đo | đỏ thắng 80% (32/40, KTC 65,24%–89,5%), hòa 0/40, đối thủ đỏ thắng 17,5% (7/40, KTC 8,75%–31,95%), hòa 1/40, mô hình xanh thắng 80% (32/40, KTC 65,24%–89,5%), **thắng TB 80% (64/80, KTC 69,95%–87,3%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v08b_mappo_lg3/giai_dau.json)<br>đỏ thắng 78% (39/50, KTC 64,76%–87,25%), hòa 0/50, đối thủ đỏ thắng 40% (20/50, KTC 27,61%–53,82%), hòa 0/50, mô hình xanh thắng 60% (30/50, KTC 46,18%–72,39%), **thắng TB 69% (69/100, KTC 59,37%–77,22%) (Tốt hơn)**. [Đo lại Tesla T4](../experiments/results/lanchester_check/v08b_vs_v01_t4.json) | 0.908 [Giải riêng](../experiments/results/v08b_mappo_lg3/giai_dau.json) | 0.972 [Giải riêng](../experiments/results/v08b_mappo_lg3/giai_dau.json) | 60 | **Ứng viên**. Ứng viên trong 60 phút. Bản trung bình thắng v01 80% gộp ở giải cũ và 69% ở lượt T4; chỉ thắng v00b 2/30 khi đỏ. Một seed; league dùng mô hình train ngoài notebook. | Lặp seed và thử league chỉ từ checkpoint trong cùng notebook. |

## Quan hệ ý tưởng và trọng số

Sơ đồ này dùng quan hệ trong config. Nét liền là `parent`; nét đứt là `init_from` khác parent.

```mermaid
flowchart TD
    subgraph mappo_line["MAPPO"]
        v00c_mappo_chain_run2["v00c_mappo_chain_run2"]:::pool
        v01_mappo["v01_mappo"]:::adopted
        v04a_mappo_league_plain["v04a_mappo_league_plain"]:::over_budget
        v04b_mappo_league["v04b_mappo_league"]:::over_budget
        v05c_mappo_league2["v05c_mappo_league2"]:::over_budget
        v00a_mappo_hard35_old["v00a_mappo_hard35_old"]:::pool
        v00b_mappo_chain_run1["v00b_mappo_chain_run1"]:::pool
        v03a_mappo_bots["v03a_mappo_bots"]:::rejected
        v03b_mappo_bots_red["v03b_mappo_bots_red"]:::rejected
        v05d_mappo_league2_red["v05d_mappo_league2_red"]:::rejected
        v06a_mappo_l60_30_15["v06a_mappo_l60_30_15"]:::rejected
        v06b_mappo_l60_25_20["v06b_mappo_l60_25_20"]:::rejected
        v07a_mappo_pop2["v07a_mappo_pop2"]:::rejected
        v07b_mappo_pop3["v07b_mappo_pop3"]:::rejected
        v08a_mappo_lg1["v08a_mappo_lg1"]:::rejected
        v08b_mappo_lg3["v08b_mappo_lg3"]:::candidate
    end
    subgraph mappo_heuristic_line["MAPPO + heuristic"]
        x01c_mappo_heur_mix["x01c_mappo_heur_mix"]:::ablation
        x01a_mappo_heur_fixed["x01a_mappo_heur_fixed"]:::ablation
        x01b_mappo_heur_mask["x01b_mappo_heur_mask"]:::ablation
    end
    x01a_mappo_heur_fixed --> x01c_mappo_heur_mix
    v00b_mappo_chain_run1 --> v00c_mappo_chain_run2
    v00c_mappo_chain_run2 --> v01_mappo
    v01_mappo --> v04a_mappo_league_plain
    v04a_mappo_league_plain --> v04b_mappo_league
    v01_mappo -.-> v04b_mappo_league
    v04b_mappo_league --> v05c_mappo_league2
    v00a_mappo_hard35_old --> v00b_mappo_chain_run1
    x01a_mappo_heur_fixed --> x01b_mappo_heur_mask
    v01_mappo --> v03a_mappo_bots
    v03a_mappo_bots --> v03b_mappo_bots_red
    v05c_mappo_league2 --> v05d_mappo_league2_red
    v04b_mappo_league -.-> v05d_mappo_league2_red
    v04b_mappo_league --> v06a_mappo_l60_30_15
    v04b_mappo_league --> v06b_mappo_l60_25_20
    v01_mappo --> v07a_mappo_pop2
    v07a_mappo_pop2 --> v07b_mappo_pop3
    v06a_mappo_l60_30_15 --> v08a_mappo_lg1
    v06a_mappo_l60_30_15 --> v08b_mappo_lg3
    classDef adopted fill:#c9f2d6,stroke:#555,color:#111
    classDef candidate fill:#ffdf9b,stroke:#555,color:#111
    classDef rejected fill:#f4cccc,stroke:#555,color:#111
    classDef over_budget fill:#f9d1ab,stroke:#555,color:#111
    classDef pool fill:#d9e7f7,stroke:#555,color:#111
    classDef ablation fill:#e3d4f2,stroke:#555,color:#111
    classDef planned fill:#dddddd,stroke:#555,color:#111
```
