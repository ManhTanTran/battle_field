# Bảng so sánh các phiên bản

Tự sinh bởi `python experiments/leaderboard.py`, đừng sửa tay. Bảng phiên bản dưới đây dùng số đo trên Hard, mô hình cầm **đỏ** (như Subtask B).
S = 0.8 (W + 0.5 D) + 0.2 (kill% − death% + 100)/200. *S heuristic*: trung bình 5 heuristic (focus, phalanx, kite, ambush, flank).
*Thắng v01*: tỉ lệ thắng khi cầm đỏ trước bản MAPPO đã nộp (cầm xanh). Base policy chỉ để tham khảo, không dùng để chọn.
Cột *Nguồn*: `benchmark.json` = benchmark chuẩn (so được trực tiếp); còn lại là giải đấu riêng của từng lần chạy (seed/đối thủ khác nhau).

| Phiên bản | Thuật toán | Mô tả | Phút train | ≤ 60' | S heuristic | S base | Thắng v01 | Trạng thái | Nguồn | Nhận xét |
|---|---|---|---|---|---|---|---|---|---|---|
| `v00a_mappo_hard35_old` | MAPPO | MAPPO Hard 35 phút từ đầu, lần chạy trước bản nộp (nhánh MAPPO, mappo/rieng) | — | — | — | — | — | · mô hình cũ | — | Mô hình phát triển cũ, chỉ dùng làm đối thủ đánh giá / thành viên league. |
| `v00a_qmix` | QMIX | Checkpoint QMIX Hard và Easy của nhóm, dùng làm đối thủ đánh giá. | — | — | — | — | — | · mô hình cũ | — | Dùng để đánh giá. Chưa có log hoặc thời gian huấn luyện. |
| `v00b_mappo_chain_run1` | MAPPO | MAPPO liên tục Easy 20 → Hard 30, lần 1 (nhánh MAPPO, mappo/lien_tuc_1) | — | — | — | — | — | · mô hình cũ | — | Mô hình phát triển cũ, chỉ dùng làm đối thủ đánh giá / thành viên league. |
| `v00c_mappo_chain_run2` | MAPPO | MAPPO liên tục Easy 20 → Hard 30, lần 2 (nhánh MAPPO, mappo/lien_tuc_2) | — | — | — | — | — | · mô hình cũ | — | Mô hình phát triển cũ, chỉ dùng làm đối thủ đánh giá / thành viên league. |
| `v00d_vdn_hard35_old` | VDN | VDN Hard 35 phút từ đầu, cấu hình cũ (nhánh VDN, giai_doan_4/hard_35p) | — | — | — | — | — | · mô hình cũ | — | Mô hình phát triển cũ, chỉ dùng làm đối thủ đánh giá / thành viên league. |
| `v00e_vdn_tau003_avg` | VDN | VDN τ0.03 liên tục, bản trung bình trọng số (nhánh VDN, giai_doan_3/tau003) | — | — | — | — | — | · mô hình cũ | — | Mô hình phát triển cũ, chỉ dùng làm đối thủ đánh giá / thành viên league. |
| `v01_mappo` | MAPPO | MAPPO self-play (75% tự đấu, 25% bản cũ), train riêng Hard 35 + Easy 20 phút từ đầu | 55.3 | ✔ | 0.912 | 0.974 | — | ✅ đã nộp | headline | Bản nộp Subtask A (policy-based) và policy đề cử Subtask B. |
| `v02_vdn` | VDN | VDN soft-Q τ0.03 + Munchausen + V tập trung, liên tục Easy 20 → Hard 30 phút | 50.2 | ✔ | 0.830 | 0.957 | — | ✅ đã nộp | headline | Bản nộp Subtask A (value-based). Điểm yếu: flank (thắng 64%). |
| `v03a_mappo_bots` | MAPPO | MAPPO Hard 35 từ đầu + 20% trận gặp bot heuristic + end_bonus 2 + dead_penalty -2.5 | 35 | ✔ | 0.685 | 0.950 | 0% | ❌ loại | giai_dau.json /hard_avg | Yếu khi cầm đỏ (chỉ cầm đỏ ~1/3 số trận); thua v01 100%. |
| `v03b_mappo_bots_red` | MAPPO | Như v03a + learner cầm đỏ 90% trận gặp bản cũ/bot | 35 | ✔ | 0.927 | 0.987 | 0% | ❌ loại | giai_dau.json /hard | Giỏi trước bot/base (giảm tử vong 10–20 điểm) nhưng thua v01 100% cả hai phía: quá chuyên biệt cho đối thủ kịch bản. |
| `v04a_mappo_league_plain` | MAPPO | Từ v01 + 35 phút league 5 mô hình cũ (league_prob 0.5, past 0.4), thưởng gốc | 90.3 | ✘ | 0.923 | 0.951 | 62% | ⏱ vượt 60 phút | giai_dau.json /hard | Thắng v01 62% nhưng mất nhiều quân trước base (47%). Kém v04b. |
| `v04b_mappo_league` | MAPPO | Như v04a + 10% bot + end_bonus 1 + dead_penalty -1.5 | 90.3 | ✘ | 0.918 | 0.966 | 84% | ⏱ vượt 60 phút | giai_dau.json /hard | Thắng v01 84% (v01 thắng lại 18%), heuristic nhỉnh hơn. Chứng minh league có hiệu quả, nhưng vượt 60 phút. |
| `v05c_mappo_league2` | MAPPO | Từ v04b + 35 phút league 9 thành viên (5 cũ + v01, v02, v04a, v04b), PFSP, league_prob 0.6 | 125.3 | ✘ | 0.928 | 0.924 | 94% | ⏱ vượt 60 phút | giai_dau.json /hard_avg | Mạnh nhất: thắng v04b 94% (v04b thắng lại 14%), thắng v01 94%. Mất nhiều quân hơn trước base (76%). |
| `v05d_mappo_league2_red` | MAPPO | Như v05c + cầm đỏ 80% | 125.3 | ✘ | 0.927 | 0.926 | 74% | ❌ loại | giai_dau.json /hard_avg | Thua v05c (c thắng 67.5%, d thắng 27.5%); gần như thua sạch v00a. Cầm đỏ nhiều hơn không có lợi. |
| `v06a_mappo_l60_30_15` | MAPPO | Hard 30 phút từ đầu, rồi 15 phút league chỉ gồm snapshot của chính lần chạy (+ Easy 15 phút) | 60 | ✔ | 0.894 | 0.971 | 86% | ❌ loại | giai_dau.json /hard_avg | s1 (30 phút) thắng v01 72%; league từ snapshot của chính nó chỉ thêm rất ít (hard_avg thắng s1 58%). |
| `v06b_mappo_l60_25_20` | MAPPO | Hard 25 phút từ đầu, rồi 20 phút league chỉ gồm snapshot của chính lần chạy (+ Easy 15 phút) | 60 | ✔ | 0.915 | 0.968 | 28% | ❌ loại | giai_dau.json /hard_avg | League từ snapshot làm yếu đi: s1 thắng bản sau league 84%. |
| `v07a_mappo_pop2` | MAPPO | 2 lần train Hard song song × 40 phút (seed 1, 2), chọn bản tốt nhất | 40 | ✔ | 0.917 | 0.979 | 57% | ❌ loại | giai_dau.json /p1_avg | Máy Kaggle 4 CPU: mỗi bản chậm ~1/2 (1.7–2.1M bước); ngang v01, không hơn. |
| `v07b_mappo_pop3` | MAPPO | 3 lần train Hard song song × 40 phút | 40 | ✔ | 0.910 | 0.961 | 7% | ❌ loại | giai_dau.json /p1_avg | Mỗi bản chỉ ~1.3M bước; yếu hẳn, một bản sụp (heur S 0.12) nhưng vẫn thắng base 100% → base quá yếu để so sánh. |
| `v08a_mappo_lg1` | MAPPO | Hard 30 phút từ đầu, rồi 15 phút league 1 mô hình cũ (+ Easy 15 phút) | 60 | ✔ | 0.888 | 0.936 | 48% | ❌ loại | giai_dau.json /hard_avg | League 1 mô hình: bản sau league thua s1 (s1 thắng 75%), vẫn thua v00a. |
| `v08b_mappo_lg3` | MAPPO | Hard 30 phút từ đầu, rồi 15 phút league 3 mô hình cũ (+ Easy 15 phút) | 60 | ✔ | 0.908 | 0.972 | 80% | 🔶 ứng viên | giai_dau.json /hard_avg | Tốt nhất trong 60 phút: hard_avg thắng s1 85% (s1 thắng lại 15%), thắng v01 80% (v01 thắng lại 18%). Điểm mù: thắng v00b chỉ 7%. Mới 1 seed; đối thủ league là mô hình train ngoài notebook (cần hỏi giảng viên). |
| `v09a_vdn_rerun_s1` | VDN | VDN từ đầu, seed 1, Easy 20 → Hard 30 phút, τ=0.03 | 50.11 | ✔ | 0.804 | 0.948 | 4% | 🔶 ứng viên | benchmark.json | Đã đánh giá trong ablation VDN–QMIX. |
| `v09b_vdn_rerun_s2` | VDN | VDN từ đầu, seed 2, Easy 20 → Hard 30 phút, τ=0.03 | 50.1 | ✔ | 0.823 | 0.934 | 74% | 🔶 ứng viên | benchmark.json | Đã đánh giá trong ablation VDN–QMIX. |
| `v09c_qmix_s1` | QMIX | QMIX từ đầu, seed 1, Easy 20 → Hard 30 phút, τ=0.03 | 50.2 | ✔ | 0.851 | 0.939 | 62% | 🔶 ứng viên | benchmark.json | Đã đánh giá trong ablation VDN–QMIX. |
| `v09d_qmix_s2` | QMIX | QMIX từ đầu, seed 2, Easy 20 → Hard 30 phút, τ=0.03 | 50.13 | ✔ | 0.706 | 0.890 | 42% | 🔶 ứng viên | benchmark.json | Đã đánh giá trong ablation VDN–QMIX. |

Chi tiết từng phiên bản (lệnh train, Kaggle slug, trọng số): `experiments/configs/<id>.json`; số liệu gốc: `experiments/results/<id>/`.

## MAPPO train với heuristic — đánh giá Hard

Cả ba bản train Hard khoảng 30 phút từ đầu với seed `456`. Đối thủ đánh giá là cùng checkpoint Staff Base.
Bộ chính thức gồm 50 trận cầm đỏ, seed đầu `20261216`. Bộ bổ sung gồm 25 seed kế tiếp, mỗi seed chơi cả hai phía.
Tỷ lệ quân sống tính trên toàn bộ trận. Điểm bằng tỷ lệ thắng cộng nửa tỷ lệ hòa.

| Cấu hình | Bộ đánh giá | Thắng / hòa / thua (trận) | Win rate | Quân sống | Điểm |
|---|---|---:|---:|---:|---:|
| Heuristic cố định, tắt mask | [Chính thức](results/mappo_heuristic_study/fixed/official.json) | 17 / 31 / 2 | 34.0% | 98.37% | 0.650 |
| Heuristic cố định, tắt mask | [Bổ sung](results/mappo_heuristic_study/fixed/held_out_episodes.csv) | 16 / 30 / 4 | 32.0% | 98.84% | 0.620 |
| Heuristic cố định, bật mask | [Chính thức](results/mappo_heuristic_study/fixed_mask/official.json) | 7 / 29 / 14 | 14.0% | 96.44% | 0.430 |
| Heuristic cố định, bật mask | [Bổ sung](results/mappo_heuristic_study/fixed_mask/held_out_episodes.csv) | 4 / 29 / 17 | 8.0% | 98.47% | 0.370 |
| 50% heuristic, 50% snapshot self-play | [Chính thức](results/mappo_heuristic_study/mix_50_50/official.json) | 20 / 1 / 29 | 40.0% | 9.21% | 0.410 |
| 50% heuristic, 50% snapshot self-play | [Bổ sung](results/mappo_heuristic_study/mix_50_50/held_out_episodes.csv) | 14 / 1 / 35 | 28.0% | 8.91% | 0.290 |

[Kết quả Easy, phân tích theo seed và checkpoint](results/mappo_heuristic_study/README.md).
