# Tiến trình thí nghiệm Battle Field

Tự sinh bằng `python experiments/timeline.py` từ cấu hình và kết quả đã lưu.

## Tóm tắt

- Bài nộp dùng `v01_mappo` và `v02_vdn` cho Phần A. Checkpoint Hard của v01 là policy đề cử Phần B.
- Trong chuỗi đối đầu MAPPO đã đo, `v05c_mappo_league2` mạnh nhất. Tổng thời gian 125,3 phút vượt giới hạn 60 phút.
- `v08b_mappo_lg3` là ứng viên trong 60 phút. Lượt T4 thắng v01 69/100. Bản này có một seed train và dùng đối thủ league train ngoài notebook.
- Cùng công thức train riêng, v00a thắng v01 khi v01 cầm đỏ trong các phép đo một chiều đã lưu. Chưa đo chiều còn lại. [Đối chiếu một lượt 30 trận](../experiments/results/v05c_mappo_league2/cheo.json)
- Chạy lại cấu hình v02 với hai seed cho mức thắng v01 khi cầm đỏ là 4% và 74%. Chênh lệch giữa các lần train lớn.
- VDN và QMIX cùng pipeline chưa phân biệt được qua nhóm đối thủ chung theo ngưỡng hai seed. VDN thắng 69% (276/400, KTC 64,3%–73,33%) trong đấu chéo. [JSON đấu chéo](../experiments/results/v09_cross/benchmark.json)
- Dòng MAPPO + heuristic là nghiên cứu song song với giao thức riêng.

## Quan hệ giữa các phiên bản

Mũi tên liền là `parent`. Nét đứt là `init_from` khi lấy trọng số từ một bản khác parent.

Màu theo thứ tự: xanh lá đã nộp, vàng ứng viên, đỏ loại, cam vượt giờ, xanh lam đối chứng cũ, tím ablation, xám chưa chạy.

```mermaid
flowchart TD
    subgraph mappo_line["MAPPO"]
        v00a_mappo_hard35_old["v00a_mappo_hard35_old"]:::pool
        v00b_mappo_chain_run1["v00b_mappo_chain_run1"]:::pool
        v00c_mappo_chain_run2["v00c_mappo_chain_run2"]:::pool
        v01_mappo["v01_mappo"]:::adopted
        v03a_mappo_bots["v03a_mappo_bots"]:::rejected
        v03b_mappo_bots_red["v03b_mappo_bots_red"]:::rejected
        v04a_mappo_league_plain["v04a_mappo_league_plain"]:::over_budget
        v04b_mappo_league["v04b_mappo_league"]:::over_budget
        v05c_mappo_league2["v05c_mappo_league2"]:::over_budget
        v05d_mappo_league2_red["v05d_mappo_league2_red"]:::rejected
        v06a_mappo_l60_30_15["v06a_mappo_l60_30_15"]:::rejected
        v06b_mappo_l60_25_20["v06b_mappo_l60_25_20"]:::rejected
        v07a_mappo_pop2["v07a_mappo_pop2"]:::rejected
        v07b_mappo_pop3["v07b_mappo_pop3"]:::rejected
        v08a_mappo_lg1["v08a_mappo_lg1"]:::rejected
        v08b_mappo_lg3["v08b_mappo_lg3"]:::candidate
    end
    subgraph vdn_line["VDN"]
        v00d_vdn_hard35_old["v00d_vdn_hard35_old"]:::pool
        v00e_vdn_tau003_avg["v00e_vdn_tau003_avg"]:::pool
        v02_vdn["v02_vdn"]:::adopted
        v09a_vdn_rerun_s1["v09a_vdn_rerun_s1"]:::ablation
        v09b_vdn_rerun_s2["v09b_vdn_rerun_s2"]:::ablation
    end
    subgraph qmix_line["QMIX"]
        v00a_qmix["v00a_qmix"]:::pool
        v09c_qmix_s1["v09c_qmix_s1"]:::ablation
        v09d_qmix_s2["v09d_qmix_s2"]:::ablation
        v09e_qmix_noown_s1["v09e_qmix_noown_s1"]:::planned
    end
    subgraph mappo_heuristic_line["MAPPO + heuristic"]
        x01a_mappo_heur_fixed["x01a_mappo_heur_fixed"]:::ablation
        x01b_mappo_heur_mask["x01b_mappo_heur_mask"]:::ablation
        x01c_mappo_heur_mix["x01c_mappo_heur_mix"]:::ablation
    end
    v00a_mappo_hard35_old --> v00b_mappo_chain_run1
    v00b_mappo_chain_run1 --> v00c_mappo_chain_run2
    v00c_mappo_chain_run2 --> v01_mappo
    v01_mappo --> v03a_mappo_bots
    v03a_mappo_bots --> v03b_mappo_bots_red
    v01_mappo --> v04a_mappo_league_plain
    v04a_mappo_league_plain --> v04b_mappo_league
    v01_mappo -.-> v04b_mappo_league
    v04b_mappo_league --> v05c_mappo_league2
    v05c_mappo_league2 --> v05d_mappo_league2_red
    v04b_mappo_league -.-> v05d_mappo_league2_red
    v04b_mappo_league --> v06a_mappo_l60_30_15
    v04b_mappo_league --> v06b_mappo_l60_25_20
    v01_mappo --> v07a_mappo_pop2
    v07a_mappo_pop2 --> v07b_mappo_pop3
    v06a_mappo_l60_30_15 --> v08a_mappo_lg1
    v06a_mappo_l60_30_15 --> v08b_mappo_lg3
    v00d_vdn_hard35_old --> v00e_vdn_tau003_avg
    v00e_vdn_tau003_avg --> v02_vdn
    v02_vdn --> v09a_vdn_rerun_s1
    v02_vdn --> v09b_vdn_rerun_s2
    v02_vdn --> v09c_qmix_s1
    v02_vdn --> v09d_qmix_s2
    v09c_qmix_s1 --> v09e_qmix_noown_s1
    x01a_mappo_heur_fixed --> x01b_mappo_heur_mask
    x01a_mappo_heur_fixed --> x01c_mappo_heur_mix
    classDef adopted fill:#c9f2d6,stroke:#555,color:#111
    classDef candidate fill:#ffdf9b,stroke:#555,color:#111
    classDef rejected fill:#f4cccc,stroke:#555,color:#111
    classDef over_budget fill:#f9d1ab,stroke:#555,color:#111
    classDef pool fill:#d9e7f7,stroke:#555,color:#111
    classDef ablation fill:#e3d4f2,stroke:#555,color:#111
    classDef planned fill:#dddddd,stroke:#555,color:#111
```

## Kết quả theo từng dòng

Mỗi hướng đối đầu dùng số trận và tỷ lệ của hàng JSON gốc. Thắng TB là trung bình giữa tỷ lệ thắng khi mô hình cầm đỏ và tỷ lệ thua khi đối thủ cầm đỏ. Trận hòa không được tính là thắng. Khoảng Wilson 95% (KTC) tính trên số trận từng hướng và trên tổng số trận khi hai hướng có cùng cỡ mẫu. Nhãn so với 50% dùng KTC gộp. Khoảng này chỉ mô tả độ bất định theo số trận; hai hướng có thể dùng lại seed bản đồ, và khoảng không đo biến động giữa các lần train.

S heuristic và S base có nguồn riêng. Giải đấu cũ, benchmark chuẩn T4, Subtask A và nghiên cứu MAPPO + heuristic có lịch seed hoặc giao thức riêng. Bảng không dùng chênh lệch S giữa các giao thức để xếp hạng.

### MAPPO

Lịch train và cặp đối đầu cũ v00a–v00c được ghi ở [README nhánh MAPPO](https://github.com/ManhTanTran/battle_field/blob/6f421bf/README.md). Nguồn ghi 80 trận mỗi cặp và chỉ công bố tỷ lệ gộp đã làm tròn cho v00a gặp v00c. Chi tiết theo phe và Wilson: chưa đo.

| Version | Vấn đề bản trước | Thay đổi | So với bản trước | So với v01 | S heuristic | S base | Phút train | Kết luận | Hướng tiếp theo |
|---|---|---|---|---|---|---|---:|---|---|
| [`v00a_mappo_hard35_old`](../experiments/configs/v00a_mappo_hard35_old.json) · 1 seed train: 1 | Cần một mốc self-play Hard. | Hard 35 phút và Easy 20 phút, huấn luyện riêng từ đầu | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | **Đối chứng cũ**. Mô hình phát triển cũ, chỉ dùng làm đối thủ đánh giá / thành viên league. | Thử chuyển trọng số Easy sang Hard ở v00b. |
| [`v00b_mappo_chain_run1`](../experiments/configs/v00b_mappo_chain_run1.json) · 1 seed train: 1 | Hai lần train riêng không tái sử dụng policy Easy. | Easy 20 phút → Hard 30 phút từ chính checkpoint Easy; giữ lịch LR và entropy | `v00a_mappo_hard35_old`: chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | **Đối chứng cũ**. Giữ làm đối thủ. Trước base Hard, bản cuối thắng 100% nhưng chỉ hạ khoảng 58–62% quân địch nếu tính cả bản trung bình (README nhánh MAPPO). | Giảm LR và entropy giai đoạn Hard ở v00c. |
| [`v00c_mappo_chain_run2`](../experiments/configs/v00c_mappo_chain_run2.json) · 1 seed train: 1 | Bản nối tiếp đầu tiên kéo dài trận gặp base. | Easy 20 phút → Hard 30 phút; hạ LR (0,3 → 0,1 lần) và entropy (0,004 → 0,002) khi sang Hard | `v00b_mappo_chain_run1`: chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | **Đối chứng cũ**. Giữ làm đối thủ. Nhánh MAPPO ghi v00a thắng khoảng 79% trước bản cuối và 90% trước bản trung bình của v00c qua 80 trận mỗi cặp. | Quay về công thức train riêng ở v01. |
| [`v01_mappo`](../experiments/configs/v01_mappo.json) · 1 seed train: 1 | v00c thua v00a khoảng 79% số trận đối đầu dù điểm gặp base cao. | Quay về công thức train riêng của v00a | `v00c_mappo_chain_run2`: chưa đo | Mốc v01 | 0.912 [Bộ 5 heuristic](../experiments/results/v01_mappo/heuristic_50.json) | 0.973 [Subtask A](../experiments/results/v01_mappo/results_A.json) | 55.3 | **Đã nộp**. Bản nộp Subtask A (policy-based) và policy đề cử Subtask B.<br>`v00a_mappo_hard35_old`: đỏ thắng 20% (6/30, KTC 9,51%–37,31%), hòa 0/30, đảo phe và thắng TB: chưa đo. [Chỉ có lượt v01 cầm đỏ trong phép đo này](../experiments/results/v05c_mappo_league2/cheo.json) | Giữ v01 làm mốc; thử bot (v03a), league (v04a) và nhiều seed song song (v07a). |
| [`v03a_mappo_bots`](../experiments/configs/v03a_mappo_bots.json) · 1 seed train: 1 | Cần đa dạng hóa đối thủ khi train v01. | bot_fraction=0.2, end_bonus=2, dead_penalty=-2.5 | `v01_mappo`: đỏ thắng 0% (0/50, KTC 0%–7,13%), hòa 0/50, đối thủ đỏ thắng 100% (50/50, KTC 92,87%–100%), hòa 0/50, mô hình xanh thắng 0% (0/50, KTC 0%–7,13%), **thắng TB 0% (0/100, KTC 0%–3,7%) (Kém hơn)**. [Giải đấu cũ](../experiments/results/v03a_mappo_bots/giai_dau.json) | Xem cột bản trước | 0.685 [Giải riêng](../experiments/results/v03a_mappo_bots/giai_dau.json) | 0.950 [Giải riêng](../experiments/results/v03a_mappo_bots/giai_dau.json) | 35 | **Loại**. Yếu khi cầm đỏ (chỉ cầm đỏ ~1/3 số trận); thua v01 100%. | Tăng tỷ lệ learner cầm đỏ trong các trận bot/bản cũ ở v03b. |
| [`v03b_mappo_bots_red`](../experiments/configs/v03b_mappo_bots_red.json) · 1 seed train: 1 | v03a yếu khi đánh giá cầm đỏ và thua v01. | red_fraction=0.9 | `v03a_mappo_bots`: chưa đo | đỏ thắng 0% (0/50, KTC 0%–7,13%), hòa 0/50, đối thủ đỏ thắng 100% (50/50, KTC 92,87%–100%), hòa 0/50, mô hình xanh thắng 0% (0/50, KTC 0%–7,13%), **thắng TB 0% (0/100, KTC 0%–3,7%) (Kém hơn)**. [Giải đấu cũ](../experiments/results/v03b_mappo_bots_red/giai_dau.json) | 0.927 [Giải riêng](../experiments/results/v03b_mappo_bots_red/giai_dau.json) | 0.987 [Giải riêng](../experiments/results/v03b_mappo_bots_red/giai_dau.json) | 35 | **Loại**. Điểm trước bot viết tay và base cao hơn v03a trong hai giải dùng cùng giao thức; chưa có đấu trực tiếp v03a. Thua v01 cả 100 trận. | Thử league cố định từ v01 ở nhánh v04. |
| [`v04a_mappo_league_plain`](../experiments/configs/v04a_mappo_league_plain.json) · 1 seed train: 1 | Cần đối thủ đa dạng hơn checkpoint của chính lần train v01. | init=v01, league=5, league_prob=0.5 | `v01_mappo`: đỏ thắng 62% (31/50, KTC 48,15%–74,14%), hòa 0/50, đối thủ đỏ thắng 32% (16/50, KTC 20,76%–45,81%), hòa 0/50, mô hình xanh thắng 68% (34/50, KTC 54,19%–79,24%), **thắng TB 65% (65/100, KTC 55,25%–73,64%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v04a_mappo_league_plain/giai_dau.json) | Xem cột bản trước | 0.923 [Giải riêng](../experiments/results/v04a_mappo_league_plain/giai_dau.json) | 0.951 [Giải riêng](../experiments/results/v04a_mappo_league_plain/giai_dau.json) | 90.3 | **Vượt 60 phút**. Đối đầu v01 tốt hơn trong lượt đã đo; v04b thắng đối đầu nhưng S heuristic của v04a cao hơn. | Thêm bot và thưởng giữ quân ở v04b. |
| [`v04b_mappo_league`](../experiments/configs/v04b_mappo_league.json) · 1 seed train: 1 | v04a để mất nhiều quân trước base; cần thử thưởng giữ quân. | bot_fraction=0.1, end_bonus=1, dead_penalty=-1.5 | `v04a_mappo_league_plain`: đỏ thắng 60% (12/20, KTC 38,66%–78,12%), hòa 0/20, đối thủ đỏ thắng 25% (5/20, KTC 11,19%–46,87%), hòa 0/20, mô hình xanh thắng 75% (15/20, KTC 53,13%–88,81%), **thắng TB 67,5% (27/40, KTC 52,02%–79,92%) (Tốt hơn)**. [Đấu chéo cục bộ](../experiments/results/v04b_mappo_league/local/cheo_ba.json) · [Lượt đảo phe](../experiments/results/v04b_mappo_league/local/cheo_a.json) | đỏ thắng 84% (42/50, KTC 71,49%–91,66%), hòa 0/50, đối thủ đỏ thắng 18% (9/50, KTC 9,77%–30,8%), hòa 0/50, mô hình xanh thắng 82% (41/50, KTC 69,2%–90,23%), **thắng TB 83% (83/100, KTC 74,45%–89,11%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v04b_mappo_league/giai_dau.json) | 0.918 [Giải riêng](../experiments/results/v04b_mappo_league/giai_dau.json) | 0.966 [Giải riêng](../experiments/results/v04b_mappo_league/giai_dau.json) | 90.3 | **Vượt 60 phút**. Hơn v04a ở đối đầu (20 trận mỗi phía) và S base (0,966 so với 0,951). S heuristic thấp hơn v04a (0,918 so với 0,923). | Mở rộng league thành 9 đối thủ ở v05c và đưa pipeline về 60 phút ở v06. |
| [`v05c_mappo_league2`](../experiments/configs/v05c_mappo_league2.json) · 1 seed train: 1 | v04b còn yếu trước một số checkpoint cũ và lấy mẫu league cố định. | init=v04b, league=9, league_pfsp=true, league_prob=0.6 | `v04b_mappo_league`: đỏ thắng 94% (47/50, KTC 83,78%–97,94%), hòa 0/50, đối thủ đỏ thắng 14% (7/50, KTC 6,95%–26,19%), hòa 2/50, mô hình xanh thắng 82% (41/50, KTC 69,2%–90,23%), **thắng TB 88% (88/100, KTC 80,19%–93%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v05c_mappo_league2/giai_dau.json) | đỏ thắng 94% (47/50, KTC 83,78%–97,94%), hòa 0/50, đối thủ đỏ thắng 6% (3/50, KTC 2,06%–16,22%), hòa 1/50, mô hình xanh thắng 92% (46/50, KTC 81,16%–96,85%), **thắng TB 93% (93/100, KTC 86,25%–96,57%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v05c_mappo_league2/giai_dau.json) | 0.928 [Giải riêng](../experiments/results/v05c_mappo_league2/giai_dau.json) | 0.924 [Giải riêng](../experiments/results/v05c_mappo_league2/giai_dau.json) | 125.3 | **Vượt 60 phút**. Mạnh nhất trong chuỗi đối đầu nội bộ đã đo, vượt giờ. Thắng v04b 94% khi đỏ, thắng 82% khi xanh (v04b thắng lại 14%, hòa 4%). Mất 75,7% quân trước base trong giải riêng. | Thử đổi tỷ lệ phe với v05d song song; rút thời gian với v06. |
| [`v05d_mappo_league2_red`](../experiments/configs/v05d_mappo_league2_red.json) · 1 seed train: 1 | v05c chưa tách ảnh hưởng của tỷ lệ learner cầm đỏ. | red_fraction=0.8 | `v05c_mappo_league2`: đỏ thắng 27,5% (11/40, KTC 16,11%–42,83%), hòa 0/40, đối thủ đỏ thắng 67,5% (27/40, KTC 52,02%–79,92%), hòa 1/40, mô hình xanh thắng 30% (12/40, KTC 18,07%–45,43%), **thắng TB 28,75% (23/80, KTC 19,99%–39,46%) (Kém hơn)**. [Đấu chéo cục bộ](../experiments/results/v05c_mappo_league2/local/cheo_cd.json) | đỏ thắng 74% (37/50, KTC 60,45%–84,13%), hòa 2/50, đối thủ đỏ thắng 26% (13/50, KTC 15,87%–39,55%), hòa 0/50, mô hình xanh thắng 74% (37/50, KTC 60,45%–84,13%), **thắng TB 74% (74/100, KTC 64,63%–81,6%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v05d_mappo_league2_red/giai_dau.json) | 0.927 [Giải riêng](../experiments/results/v05d_mappo_league2_red/giai_dau.json) | 0.926 [Giải riêng](../experiments/results/v05d_mappo_league2_red/giai_dau.json) | 125.3 | **Loại**. Train song song từ v04b. Trong đấu chéo với v05c, v05d thắng 27,5% khi đỏ và 30% khi xanh. Trước v00a chỉ thắng 7,5% khi đỏ trong lượt cục bộ. | Giữ v05c làm đối chứng, ưu tiên ngân sách ở v06. |
| [`v06a_mappo_l60_30_15`](../experiments/configs/v06a_mappo_l60_30_15.json) · 1 seed train: 1 | v04b vượt giới hạn 60 phút và dùng trọng số từ lần khác. | trong 60 phút, league = snapshot của chính nó | `v04b_mappo_league`: đỏ thắng 54% (27/50, KTC 40,4%–67,03%), hòa 1/50, đối thủ đỏ thắng 34% (17/50, KTC 22,44%–47,85%), hòa 0/50, mô hình xanh thắng 66% (33/50, KTC 52,15%–77,56%), **thắng TB 60% (60/100, KTC 50,2%–69,06%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v06a_mappo_l60_30_15/giai_dau.json) | đỏ thắng 86% (43/50, KTC 73,81%–93,05%), hòa 0/50, đối thủ đỏ thắng 20% (10/50, KTC 11,24%–33,04%), hòa 0/50, mô hình xanh thắng 80% (40/50, KTC 66,96%–88,76%), **thắng TB 83% (83/100, KTC 74,45%–89,11%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v06a_mappo_l60_30_15/giai_dau.json) | 0.894 [Giải riêng](../experiments/results/v06a_mappo_l60_30_15/giai_dau.json) | 0.971 [Giải riêng](../experiments/results/v06a_mappo_l60_30_15/giai_dau.json) | 60 | **Loại**. Bản trung bình thắng v04b 60% gộp hai phía. So với snapshot s1 cùng lượt, bản trung bình thắng 58% khi đỏ và 54% khi xanh. | Thử thay snapshot bằng 1 hoặc 3 mô hình cũ ở v08a/b. |
| [`v06b_mappo_l60_25_20`](../experiments/configs/v06b_mappo_l60_25_20.json) · 1 seed train: 1 | Cần đo phương án dành nhiều phút hơn cho league trong 60 phút. | trong 60 phút, league = snapshot của chính nó | `v04b_mappo_league`: đỏ thắng 32% (16/50, KTC 20,76%–45,81%), hòa 1/50, đối thủ đỏ thắng 70% (35/50, KTC 56,25%–80,9%), hòa 0/50, mô hình xanh thắng 30% (15/50, KTC 19,1%–43,75%), **thắng TB 31% (31/100, KTC 22,78%–40,63%) (Kém hơn)**. [Giải đấu cũ](../experiments/results/v06b_mappo_l60_25_20/giai_dau.json) | đỏ thắng 28% (14/50, KTC 17,47%–41,67%), hòa 0/50, đối thủ đỏ thắng 78% (39/50, KTC 64,76%–87,25%), hòa 0/50, mô hình xanh thắng 22% (11/50, KTC 12,75%–35,24%), **thắng TB 25% (25/100, KTC 17,55%–34,3%) (Kém hơn)**. [Giải đấu cũ](../experiments/results/v06b_mappo_l60_25_20/giai_dau.json) | 0.915 [Giải riêng](../experiments/results/v06b_mappo_l60_25_20/giai_dau.json) | 0.968 [Giải riêng](../experiments/results/v06b_mappo_l60_25_20/giai_dau.json) | 60 | **Loại**. Bản trung bình chỉ thắng v04b 31% gộp. Snapshot s1 cầm đỏ thắng bản cuối 84% và thắng bản trung bình 82%. | Dùng lịch 30 + 15 phút của v06a làm mốc cho v08. |
| [`v07a_mappo_pop2`](../experiments/configs/v07a_mappo_pop2.json) · 2 seed train: 1, 2 | Một lượt v01 chưa phản ánh độ biến động theo seed. | Chạy 2 lượt Hard song song, mỗi lượt 40 phút | `v01_mappo`: đỏ thắng 56,67% (17/30, KTC 39,2%–72,62%), hòa 0/30, đối thủ đỏ thắng 43,33% (13/30, KTC 27,38%–60,8%), hòa 0/30, mô hình xanh thắng 56,67% (17/30, KTC 39,2%–72,62%), **thắng TB 56,67% (34/60, KTC 44,1%–68,43%) (Chưa phân biệt được)**. [Giải đấu cũ](../experiments/results/v07a_mappo_pop2/giai_dau.json) | Xem cột bản trước | 0.917 [Giải riêng](../experiments/results/v07a_mappo_pop2/giai_dau.json) | 0.979 [Giải riêng](../experiments/results/v07a_mappo_pop2/giai_dau.json) | 40 | **Loại**. Điểm đối đầu với v01 chưa phân biệt được ở 30 trận mỗi phía. Hai lượt chia sẻ 4 CPU. | Tăng từ 2 lên 3 lượt song song ở v07b. |
| [`v07b_mappo_pop3`](../experiments/configs/v07b_mappo_pop3.json) · 3 seed train: 1, 2, 3 | Chưa rõ tăng số seed song song có tìm được checkpoint mạnh hơn. | Chạy 3 lượt Hard song song, mỗi lượt 40 phút | `v07a_mappo_pop2`: chưa đo | đỏ thắng 6,67% (2/30, KTC 1,85%–21,32%), hòa 0/30, đối thủ đỏ thắng 96,67% (29/30, KTC 83,33%–99,41%), hòa 0/30, mô hình xanh thắng 3,33% (1/30, KTC 0,59%–16,67%), **thắng TB 5% (3/60, KTC 1,71%–13,7%) (Kém hơn)**. [Giải đấu cũ](../experiments/results/v07b_mappo_pop3/giai_dau.json) | 0.910 [Giải riêng](../experiments/results/v07b_mappo_pop3/giai_dau.json) | 0.961 [Giải riêng](../experiments/results/v07b_mappo_pop3/giai_dau.json) | 40 | **Loại**. Không có đấu trực tiếp với v07a. Bản được ghi trong bảng thắng v01 5% gộp; một checkpoint có S heuristic khoảng 0,12 dù vẫn thắng base 100%. | Ưu tiên track league một lần chạy ở v08. |
| [`v08a_mappo_lg1`](../experiments/configs/v08a_mappo_lg1.json) · 1 seed train: 1 | League snapshot của v06a chỉ cải thiện ít so với s1. | league = 1 mô hình cũ | `v06a_mappo_l60_30_15`: chưa đo | đỏ thắng 47,5% (19/40, KTC 32,94%–62,5%), hòa 0/40, đối thủ đỏ thắng 55% (22/40, KTC 39,83%–69,29%), hòa 2/40, mô hình xanh thắng 40% (16/40, KTC 26,35%–55,4%), **thắng TB 43,75% (35/80, KTC 33,41%–54,66%) (Chưa phân biệt được)**. [Giải đấu cũ](../experiments/results/v08a_mappo_lg1/giai_dau.json) | 0.888 [Giải riêng](../experiments/results/v08a_mappo_lg1/giai_dau.json) | 0.936 [Giải riêng](../experiments/results/v08a_mappo_lg1/giai_dau.json) | 60 | **Loại**. Bản trung bình thua snapshot s1 trong cùng lượt, chưa có đối đầu với v06a bản cuối. | Đối chiếu nhánh dùng 3 đối thủ league ở v08b. |
| [`v08b_mappo_lg3`](../experiments/configs/v08b_mappo_lg3.json) · 1 seed train: 1 | Cần đa dạng đối thủ league trong 60 phút. | league = 3 mô hình cũ | `v06a_mappo_l60_30_15`: chưa đo | đỏ thắng 80% (32/40, KTC 65,24%–89,5%), hòa 0/40, đối thủ đỏ thắng 17,5% (7/40, KTC 8,75%–31,95%), hòa 1/40, mô hình xanh thắng 80% (32/40, KTC 65,24%–89,5%), **thắng TB 80% (64/80, KTC 69,95%–87,3%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v08b_mappo_lg3/giai_dau.json)<br>đỏ thắng 78% (39/50, KTC 64,76%–87,25%), hòa 0/50, đối thủ đỏ thắng 40% (20/50, KTC 27,61%–53,82%), hòa 0/50, mô hình xanh thắng 60% (30/50, KTC 46,18%–72,39%), **thắng TB 69% (69/100, KTC 59,37%–77,22%) (Tốt hơn)**. [Đo lại Tesla T4](../experiments/results/lanchester_check/v08b_vs_v01_t4.json) | 0.908 [Giải riêng](../experiments/results/v08b_mappo_lg3/giai_dau.json) | 0.972 [Giải riêng](../experiments/results/v08b_mappo_lg3/giai_dau.json) | 60 | **Ứng viên**. Ứng viên trong 60 phút. Bản trung bình thắng v01 80% gộp ở giải cũ và 69% ở lượt T4; chỉ thắng v00b 2/30 khi đỏ. Một seed; league dùng mô hình train ngoài notebook. | Lặp seed và thử league chỉ từ checkpoint trong cùng notebook. |

### VDN

Mốc không có ID giữa v00d và v00e: Munchausen τ=0,1 thắng base 0% trên Easy. Thử bỏ Munchausen, tăng thưởng tiếp cận, kéo dài khám phá và hạ τ. τ=0,03 đạt 70,0% trước ba bot trên Easy ở lượt dò; dùng cấu hình đó cho bước kế tiếp. [Nguồn nhánh VDN](https://github.com/ManhTanTran/battle_field/blob/90a7957/README.md)

| Version | Vấn đề bản trước | Thay đổi | So với bản trước | So với v01 | S heuristic | S base | Phút train | Kết luận | Hướng tiếp theo |
|---|---|---|---|---|---|---|---:|---|---|
| [`v00d_vdn_hard35_old`](../experiments/configs/v00d_vdn_hard35_old.json) · 1 seed train: 1 | Cần mốc VDN cấu hình cũ trên Hard. | VDN Hard 35 phút từ đầu, cấu hình cũ (nhánh VDN, giai_doan_4/hard_35p) | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | **Đối chứng cũ**. Mô hình phát triển cũ, chỉ dùng làm đối thủ đánh giá / thành viên league. | Thử V tập trung, Munchausen và dò τ trước v00e. |
| [`v00e_vdn_tau003_avg`](../experiments/configs/v00e_vdn_tau003_avg.json) · 1 seed train: 1 | Bản cũ yếu khi gặp bot; thử nghiệm trung gian Munchausen τ=0,1 sụp trên Easy. | V tập trung, Munchausen τ=0,03, Easy 20 phút → Hard 30 phút; lấy bản trung bình | `v00d_vdn_hard35_old`: chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | **Đối chứng cũ**. Mô hình phát triển cũ, chỉ dùng làm đối thủ đánh giá / thành viên league. | Chọn τ=0,03 và kiểm tra lại checkpoint trong lượt nộp v02. |
| [`v02_vdn`](../experiments/configs/v02_vdn.json) · 1 seed train: 1 | Cần huấn luyện và chọn checkpoint riêng cho lượt nộp. | Giữ lịch Easy 20 → Hard 30 và τ=0,03; chọn checkpoint bằng bot | `v00e_vdn_tau003_avg`: chưa đo | chưa đo | 0.830 [Bộ 5 heuristic](../experiments/results/v02_vdn/heuristic_50.json) | 0.960 [Subtask A](../experiments/results/v02_vdn/results_A.json) | 50.2 | **Đã nộp**. Bản nộp Subtask A (value-based). Điểm yếu: flank (thắng 64%). | Chạy lại v02 ở hai seed và dùng cùng quy trình làm đối chứng QMIX. |
| [`v09a_vdn_rerun_s1`](../experiments/configs/v09a_vdn_rerun_s1.json) · 1 seed train: 1 | Một lần train v02 chưa cho thấy độ dao động. | Chạy lại cấu hình v02 với seed 1 | `v02_vdn`: đỏ thắng 38% (19/50, KTC 25,86%–51,85%), hòa 0/50, đối thủ đỏ thắng 46% (23/50, KTC 32,97%–59,6%), hòa 0/50, mô hình xanh thắng 54% (27/50, KTC 40,4%–67,03%), **thắng TB 46% (46/100, KTC 36,56%–55,74%) (Chưa phân biệt được)**. [Benchmark chuẩn T4](../experiments/results/v09a_vdn_rerun_s1/benchmark.json) | đỏ thắng 4% (2/50, KTC 1,1%–13,46%), hòa 0/50, đối thủ đỏ thắng 90% (45/50, KTC 78,64%–95,65%), hòa 0/50, mô hình xanh thắng 10% (5/50, KTC 4,35%–21,36%), **thắng TB 7% (7/100, KTC 3,43%–13,75%) (Kém hơn)**. [Benchmark chuẩn T4](../experiments/results/v09a_vdn_rerun_s1/benchmark.json) | 0.804 [Benchmark chuẩn](../experiments/results/v09a_vdn_rerun_s1/benchmark.json) | 0.948 [Benchmark chuẩn](../experiments/results/v09a_vdn_rerun_s1/benchmark.json) | 50.11 | **Ablation**. Cùng quy trình v02, train lại từ đầu. | Đối chiếu seed 2 và mixer QMIX cùng seed. |
| [`v09b_vdn_rerun_s2`](../experiments/configs/v09b_vdn_rerun_s2.json) · 1 seed train: 2 | Chưa biết kết quả v02 thay đổi ra sao theo seed. | Chạy lại cấu hình v02 với seed 2 | `v02_vdn`: đỏ thắng 64% (32/50, KTC 50,14%–75,86%), hòa 0/50, đối thủ đỏ thắng 34% (17/50, KTC 22,44%–47,85%), hòa 1/50, mô hình xanh thắng 64% (32/50, KTC 50,14%–75,86%), **thắng TB 64% (64/100, KTC 54,24%–72,73%) (Tốt hơn)**. [Benchmark chuẩn T4](../experiments/results/v09b_vdn_rerun_s2/benchmark.json) | đỏ thắng 74% (37/50, KTC 60,45%–84,13%), hòa 0/50, đối thủ đỏ thắng 16% (8/50, KTC 8,34%–28,51%), hòa 0/50, mô hình xanh thắng 84% (42/50, KTC 71,49%–91,66%), **thắng TB 79% (79/100, KTC 70,02%–85,83%) (Tốt hơn)**. [Benchmark chuẩn T4](../experiments/results/v09b_vdn_rerun_s2/benchmark.json) | 0.823 [Benchmark chuẩn](../experiments/results/v09b_vdn_rerun_s2/benchmark.json) | 0.934 [Benchmark chuẩn](../experiments/results/v09b_vdn_rerun_s2/benchmark.json) | 50.1 | **Ablation**. Mức thắng v01 khác lớn so với v09a. | Tăng số seed độc lập trước khi kết luận về thuật toán. |

### QMIX

| Version | Vấn đề bản trước | Thay đổi | So với bản trước | So với v01 | S heuristic | S base | Phút train | Kết luận | Hướng tiếp theo |
|---|---|---|---|---|---|---|---:|---|---|
| [`v00a_qmix`](../experiments/configs/v00a_qmix.json) · seed train chưa có | Cần mốc QMIX của đồng đội để đối chiếu checkpoint. | Checkpoint Easy/Hard do đồng đội cung cấp; log và seed train chưa có | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | **Đối chứng cũ**. Dùng để đánh giá. Chưa có log hoặc thời gian huấn luyện. | Tạo QMIX cùng quy trình VDN để đo riêng thay đổi mixer. |
| [`v09c_qmix_s1`](../experiments/configs/v09c_qmix_s1.json) · 1 seed train: 1 | QMIX đồng đội thiếu log nên chưa cô lập tác động của mixer. | mixer QMIX thay phép cộng | `v02_vdn`: đỏ thắng 88% (44/50, KTC 76,2%–94,38%), hòa 1/50, đối thủ đỏ thắng 12% (6/50, KTC 5,62%–23,8%), hòa 0/50, mô hình xanh thắng 88% (44/50, KTC 76,2%–94,38%), **thắng TB 88% (88/100, KTC 80,19%–93%) (Tốt hơn)**. [Benchmark chuẩn T4](../experiments/results/v09c_qmix_s1/benchmark.json) | đỏ thắng 62% (31/50, KTC 48,15%–74,14%), hòa 5/50, đối thủ đỏ thắng 28% (14/50, KTC 17,47%–41,67%), hòa 5/50, mô hình xanh thắng 62% (31/50, KTC 48,15%–74,14%), **thắng TB 62% (62/100, KTC 52,21%–70,9%) (Tốt hơn)**. [Benchmark chuẩn T4](../experiments/results/v09c_qmix_s1/benchmark.json) | 0.851 [Benchmark chuẩn](../experiments/results/v09c_qmix_s1/benchmark.json) | 0.939 [Benchmark chuẩn](../experiments/results/v09c_qmix_s1/benchmark.json) | 50.2 | **Ablation**. So với VDN cùng seed, kết quả phụ thuộc đối thủ và checkpoint.<br>`v09a_vdn_rerun_s1`: đỏ thắng 22% (11/50, KTC 12,75%–35,24%), hòa 3/50, đối thủ đỏ thắng 54% (27/50, KTC 40,4%–67,03%), hòa 2/50, mô hình xanh thắng 42% (21/50, KTC 29,38%–55,77%), **thắng TB 32% (32/100, KTC 23,67%–41,66%) (Kém hơn)**. [Đấu chéo, cùng seed train 1](../experiments/results/v09_cross/benchmark.json) | Lặp seed ở v09d và thử bỏ loss phụ ở v09e. |
| [`v09d_qmix_s2`](../experiments/configs/v09d_qmix_s2.json) · 1 seed train: 2 | Một lần QMIX cùng pipeline chưa phản ánh độ nhạy theo seed. | mixer QMIX thay phép cộng | `v02_vdn`: đỏ thắng 22% (11/50, KTC 12,75%–35,24%), hòa 0/50, đối thủ đỏ thắng 66% (33/50, KTC 52,15%–77,56%), hòa 2/50, mô hình xanh thắng 30% (15/50, KTC 19,1%–43,75%), **thắng TB 26% (26/100, KTC 18,4%–35,37%) (Kém hơn)**. [Benchmark chuẩn T4](../experiments/results/v09d_qmix_s2/benchmark.json) | đỏ thắng 42% (21/50, KTC 29,38%–55,77%), hòa 0/50, đối thủ đỏ thắng 64% (32/50, KTC 50,14%–75,86%), hòa 0/50, mô hình xanh thắng 36% (18/50, KTC 24,14%–49,86%), **thắng TB 39% (39/100, KTC 30,02%–48,8%) (Kém hơn)**. [Benchmark chuẩn T4](../experiments/results/v09d_qmix_s2/benchmark.json) | 0.706 [Benchmark chuẩn](../experiments/results/v09d_qmix_s2/benchmark.json) | 0.890 [Benchmark chuẩn](../experiments/results/v09d_qmix_s2/benchmark.json) | 50.13 | **Ablation**. Chênh lệch theo seed lớn, chưa có kết luận về lợi thế thuật toán trước đối thủ chung.<br>`v09b_vdn_rerun_s2`: đỏ thắng 18% (9/50, KTC 9,77%–30,8%), hòa 0/50, đối thủ đỏ thắng 90% (45/50, KTC 78,64%–95,65%), hòa 0/50, mô hình xanh thắng 10% (5/50, KTC 4,35%–21,36%), **thắng TB 14% (14/100, KTC 8,53%–22,14%) (Kém hơn)**. [Đấu chéo, cùng seed train 2](../experiments/results/v09_cross/benchmark.json) | Lặp thêm seed để kiểm tra độ ổn định của mixer. |
| [`v09e_qmix_noown_s1`](../experiments/configs/v09e_qmix_noown_s1.json) · seed train chưa có | Chưa cô lập tác động của loss riêng từng agent. | Đặt own_loss=0 | `v09c_qmix_s1`: chưa đo | chưa đo | chưa đo | chưa đo | 50 (dự kiến) | **Chưa chạy**. 50 phút là ngân sách dự kiến. | Chưa chạy; kế hoạch giữ seed 1 và đối chiếu v09c. |

### MAPPO + heuristic

Phép so sánh với bản fixed dùng kết quả trước cùng Staff Base. Đấu trực tiếp giữa các checkpoint: chưa đo. [Giao thức và kết quả gốc](../experiments/results/mappo_heuristic_study/README.md)

| Version | Vấn đề bản trước | Thay đổi | So với bản trước | So với v01 | S heuristic | S base | Phút train | Kết luận | Hướng tiếp theo |
|---|---|---|---|---|---|---|---:|---|---|
| [`x01a_mappo_heur_fixed`](../experiments/configs/x01a_mappo_heur_fixed.json) · 1 seed mỗi map: easy 123, hard 456 | Cần mốc cho nghiên cứu train với heuristic trong code riêng. | Heuristic cố định, tắt mask | chưa đo | chưa đo | chưa đo | chưa đo | 54.85 | **Ablation**. Mốc ablation của nghiên cứu song song. | Dùng làm đối chứng cho bật mask và trộn đối thủ. |
| [`x01b_mappo_heur_mask`](../experiments/configs/x01b_mappo_heur_mask.json) · 1 seed mỗi map: easy 123, hard 456 | Bản fixed chưa thử giới hạn hành động bằng mask. | Heuristic cố định, bật mask | `x01a_mappo_heur_fixed`: chưa đo · Điểm thắng + ½ hòa trước Staff Base: 0.37 so với 0.62. [50 trận bổ sung mỗi checkpoint, đổi phe](../experiments/results/mappo_heuristic_study/fixed_mask/vs_fixed_held_out.json) | chưa đo | chưa đo | chưa đo | 54.87 | **Ablation**. Điểm Hard bổ sung giảm so với fixed trước Staff Base. | Giữ fixed làm mốc Hard; phân tích riêng theo map. |
| [`x01c_mappo_heur_mix`](../experiments/configs/x01c_mappo_heur_mix.json) · 1 seed mỗi map: easy 123, hard 456 | Bản fixed chỉ gặp một đối thủ trong train. | 50% heuristic, 50% snapshot self-play | `x01a_mappo_heur_fixed`: chưa đo · Điểm thắng + ½ hòa trước Staff Base: 0.29 so với 0.62. [50 trận bổ sung mỗi checkpoint, đổi phe](../experiments/results/mappo_heuristic_study/mix_50_50/vs_fixed_held_out.json) | chưa đo | chưa đo | chưa đo | 54.85 | **Ablation**. Điểm Hard chính thức và bổ sung giảm so với fixed trước Staff Base. | Đối chiếu riêng mức hạ quân và mất quân trước khi đổi tỷ lệ trộn. |

## Bài học từ số liệu

- **Đấu chéo tách được hiệu ứng phe.** v04b thắng v04a 67,5% gộp trên 40 trận, trong khi S heuristic giảm từ 0,923 xuống 0,918. Hai con số trả lời hai câu hỏi khác nhau. [Đối đầu cục bộ](../experiments/results/v04b_mappo_league/local/cheo_ba.json)
- **Ép learner cầm đỏ không bảo đảm checkpoint mạnh hơn.** v03b thua v01 ở cả hai lượt; v05d thắng 28,75% gộp trước v05c. [JSON v03b](../experiments/results/v03b_mappo_bots_red/giai_dau.json) · [JSON v05c–v05d](../experiments/results/v05c_mappo_league2/local/cheo_cd.json)
- **Chi phí của league và độ ổn định cần đo riêng.** Hai lịch v06 thắng v04b 60% và 31% gộp. v08b thắng v01 ở cả hai phép đo, nhưng chỉ thắng v00b 2/30 khi cầm đỏ. [JSON v06a](../experiments/results/v06a_mappo_l60_30_15/giai_dau.json) · [JSON v06b](../experiments/results/v06b_mappo_l60_25_20/giai_dau.json) · [JSON v08b](../experiments/results/v08b_mappo_lg3/cheo.json)
- **Kết quả ablation phụ thuộc checkpoint.** VDN thắng 69% (276/400, KTC 64,3%–73,33%) trong đấu chéo. [JSON đấu chéo](../experiments/results/v09_cross/benchmark.json) Phép đo này dùng bốn checkpoint cụ thể. [Đối chiếu trước đối thủ chung](ABLATION_VDN_QMIX.md)

### Đối đầu với checkpoint s1a

`s1a.pt` của v08a và v08b trùng SHA-256 với `s1.pt` ở mốc Hard 30 phút của v06a trong bản lưu cục bộ. Checksum MD5 `dbbea644252a5248d03c8691113c2edb` cũng khớp cả hai log v08. [Log v06a](../experiments/results/v06a_mappo_l60_30_15/kaggle_log.txt) · [Log v08a](../experiments/results/v08a_mappo_lg1/kaggle_log.txt) · [Log v08b](../experiments/results/v08b_mappo_lg3/kaggle_log.txt)

- `v08a_mappo_lg1` trước `s1a`: đỏ thắng 32,5% (13/40, KTC 20,08%–47,98%), s1a đỏ thắng 65% (26/40, KTC 49,51%–77,87%), **thắng TB 33,75% (27/80, KTC 24,35%–44,64%) (Kém hơn)**. [Giải đấu cũ](../experiments/results/v08a_mappo_lg1/giai_dau.json)
- `v08b_mappo_lg3` trước `s1a`: đỏ thắng 95% (38/40, KTC 83,5%–98,62%), s1a đỏ thắng 5% (2/40, KTC 1,38%–16,5%), **thắng TB 95% (76/80, KTC 87,84%–98,04%) (Tốt hơn)**. [Giải đấu cũ](../experiments/results/v08b_mappo_lg3/giai_dau.json)

## Kiểm chứng phụ Lanchester

Đây là phép đánh giá riêng với ba preset `cautious`, `balanced`, `aggressive`. Bốn mô hình thắng **600/600** khi cầm đỏ. Ba preset thuộc mã đánh giá nội bộ do commit `c72353d` của Tran Manh Tan đưa vào. Repo chưa xác nhận ai viết mã hoặc đối chiếu với heuristic của đồng đội, nên kết luận chỉ áp dụng cho ba preset đã chạy. [Mã preset](../bzrl/baselines/lanchester.py) · [Báo cáo CPU và T4](../experiments/results/lanchester_check/lanchester.md)

## Việc chưa làm

- Chưa có đấu trực tiếp v03b–v03a, v07b–v07a, v08a–v06a hay v08b–v06a bản cuối.
- Chưa chạy v09e. Chưa có log train cho QMIX đồng đội. Cần nhiều seed train hơn để đánh giá v08b và khái quát ablation.
- Các cặp trước/sau chưa có nguồn hai chiều được ghi «chưa đo».
