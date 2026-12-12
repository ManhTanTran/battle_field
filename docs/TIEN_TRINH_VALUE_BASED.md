# Tiến trình Value-based

**Đây là thứ tự trình bày theo sức mạnh trong phạm vi dữ liệu đã đo.** Thứ tự thời gian và quan hệ kế thừa trọng số được mô tả riêng. Một số bậc là mốc chẩn đoán hoặc bản chính thức cùng công thức, với thứ tự sức mạnh chưa xác định.

Tự sinh bằng `python experiments/timeline.py`. [So sánh hai nhánh](TIEN_TRINH_THI_NGHIEM.md).

## Các bậc trình bày

Thắng TB tính bằng trung bình tỷ lệ thắng khi mô hình cầm đỏ và tỷ lệ thua khi đối thủ cầm đỏ. Trận hòa không được tính là thắng. KTC là Wilson 95% cho mỗi hướng hoặc cho tổng số trận khi hai hướng có cùng cỡ mẫu. KTC phản ánh số trận đánh giá, còn các lượt có thể dùng lại seed bản đồ. Độ dao động giữa các lần train cần nhiều seed train riêng.

Mức bằng chứng «có đối chứng» nói về kết quả của checkpoint trong giao thức đo chung. Giải thích nguyên nhân được giới hạn theo những yếu tố đã thay đổi trong từng lượt.

| Bậc | Phiên bản | Vấn đề bậc trước | Thay đổi | Kết quả so với bậc trước | Giải thích | Mức bằng chứng |
|---:|---|---|---|---|---|---|
| 1 | [`v00d_vdn_hard35_old`](../experiments/configs/v00d_vdn_hard35_old.json) | Cần mốc Hard với VDN cũ. | VDN Hard 35 phút từ đầu, cấu hình cũ (nhánh VDN, giai_doan_4/hard_35p) | Mốc đầu của dòng. | Checkpoint cũ để đối chiếu. Giữ riêng kết quả khi gặp bot và khi gặp Staff Base. | phù hợp với số liệu |
| 2 | VDN Munchausen τ=0,1 (mốc chưa có ID) | v00d yếu trước một số bot. Cần kiểm tra V tập trung và Munchausen. | Easy 20 → Hard 30 phút; dùng V tập trung và Munchausen τ=0,1. | Đối đầu v00d: chưa đo. Trên Easy trước Staff Base, cả bản cuối và bản trung bình thắng 0% (0/20, KTC 0%–16,11%) khi cầm đỏ. Cầm xanh: chưa đo. [README nhánh VDN](https://github.com/ManhTanTran/battle_field/blob/90a7957/README.md) | Bước chẩn đoán: log ghi Q âm và tránh giao tranh. Kết quả Easy sụp không xác lập bậc mạnh hơn v00d. | phù hợp với số liệu |
| 3 | [`v00e_vdn_tau003_avg`](../experiments/configs/v00e_vdn_tau003_avg.json) | Munchausen τ=0,1 làm cấu hình Easy sụp trong lượt trên. | V tập trung, Munchausen τ=0,03, Easy 20 phút → Hard 30 phút; lấy bản trung bình | Đối đầu τ=0,1: chưa đo. Trước Staff Base trên Easy, bản trung bình τ=0,03 thắng 85% (17/20, KTC 63,96%–94,76%) khi đỏ; bản trung bình τ=0,1 thắng 0% (0/20, KTC 0%–16,11%) khi đỏ. Cầm xanh: chưa đo. [README nhánh VDN](https://github.com/ManhTanTran/battle_field/blob/90a7957/README.md) | Hạ τ làm giảm độ lớn phần thưởng Munchausen. Số trước Staff Base phù hợp với cách giải thích này; lượt dò còn thử các thay đổi khác, với một seed mỗi cấu hình. | phù hợp với số liệu |
| 4 | [`v02_vdn`](../experiments/configs/v02_vdn.json) | Cần chọn checkpoint và lưu kết quả của lần chạy chính thức. | Giữ lịch Easy 20 → Hard 30 và τ=0,03; chọn checkpoint bằng bot | `v00e_vdn_tau003_avg`: chưa đo | Lần chạy chính thức của công thức v00e. Chưa xác định bản nào mạnh hơn trong đấu đối đầu. | giả thuyết |

## Mốc ngoài và ablation

- `v00a_qmix` là checkpoint đồng đội, chưa có log train. Thứ tự sức mạnh so với v00d: **chưa đo**. [Kết quả trước hai heuristic](../experiments/results/v00a_qmix/arena_hard_50_per_side_seed76000000.json)
- Qua đối thủ chung, ablation VDN–QMIX chưa phân biệt được theo ngưỡng hai seed. VDN thắng 69% (276/400, KTC 64,3%–73,33%) trong đấu chéo. [JSON đấu chéo](../experiments/results/v09_cross/benchmark.json) Kết quả đấu chéo đại diện cho bốn checkpoint đã chạy. [Báo cáo ablation](ABLATION_VDN_QMIX.md)
- v09c đấu thêm 400 trận với v01, v04b, v05c và v08b. [Bảng QMIX v09c gặp MAPPO](TIEN_TRINH_THI_NGHIEM.md#qmix-v09c-gặp-mappo)
- `v09e` bỏ loss riêng từng agent (`own_loss=0`) so với v09c, cùng seed train 1. S heuristic giảm từ 0.851 xuống 0.045. Chưa đo đối đầu trực tiếp với v09c và chưa chạy VDN với `own_loss=0`. [Bảng đối chiếu](ABLATION_VDN_QMIX.md#qmix-seed-1-với-own_loss0)

## Chi tiết từng phiên bản

Bảng chi tiết đối chiếu theo `parent` và mốc đã nộp của family. S heuristic và S base có nguồn riêng. Chỉ so S giữa các lượt dùng cùng giao thức.

| Version | Vấn đề bản trước | Thay đổi | So với parent | So với v02_vdn | S heuristic | S base | Phút train | Kết luận | Hướng tiếp theo |
|---|---|---|---|---|---|---|---:|---|---|
| [`v00d_vdn_hard35_old`](../experiments/configs/v00d_vdn_hard35_old.json) · 1 seed train: 1 | Cần mốc VDN cấu hình cũ trên Hard. | VDN Hard 35 phút từ đầu, cấu hình cũ (nhánh VDN, giai_doan_4/hard_35p) | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | **Đối chứng cũ**. Mô hình phát triển cũ, chỉ dùng làm đối thủ đánh giá / thành viên league. | Thử V tập trung, Munchausen và dò τ trước v00e. |
| [`v00e_vdn_tau003_avg`](../experiments/configs/v00e_vdn_tau003_avg.json) · 1 seed train: 1 | Bản cũ yếu khi gặp bot; thử nghiệm trung gian Munchausen τ=0,1 sụp trên Easy. | V tập trung, Munchausen τ=0,03, Easy 20 phút → Hard 30 phút; lấy bản trung bình | `v00d_vdn_hard35_old`: chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | **Đối chứng cũ**. Mô hình phát triển cũ, chỉ dùng làm đối thủ đánh giá / thành viên league. | Chọn τ=0,03 và kiểm tra lại checkpoint trong lượt nộp v02. |
| [`v02_vdn`](../experiments/configs/v02_vdn.json) · 1 seed train: 1 | Cần huấn luyện và chọn checkpoint riêng cho lượt nộp. | Giữ lịch Easy 20 → Hard 30 và τ=0,03; chọn checkpoint bằng bot | `v00e_vdn_tau003_avg`: chưa đo | Mốc đã nộp | 0.830 [Bộ 5 heuristic](../experiments/results/v02_vdn/heuristic_50.json) | 0.960 [Subtask A](../experiments/results/v02_vdn/results_A.json) | 50.2 | **Đã nộp**. Bản nộp Subtask A (value-based). Điểm yếu: flank (thắng 64%). | Chạy lại v02 ở hai seed và dùng cùng quy trình làm đối chứng QMIX. |
| [`v00a_qmix`](../experiments/configs/v00a_qmix.json) · seed train chưa có | Cần mốc QMIX của đồng đội để đối chiếu checkpoint. | Checkpoint Easy/Hard do đồng đội cung cấp; log và seed train chưa có | chưa đo | chưa đo | chưa đo | chưa đo | chưa đo | **Đối chứng cũ**. Dùng để đánh giá. Chưa có log hoặc thời gian huấn luyện. | Tạo QMIX cùng quy trình VDN để đo riêng thay đổi mixer. |
| [`v09c_qmix_s1`](../experiments/configs/v09c_qmix_s1.json) · 1 seed train: 1 | QMIX đồng đội thiếu log nên chưa cô lập tác động của mixer. | mixer QMIX thay phép cộng | `v02_vdn`: đỏ thắng 88% (44/50, KTC 76,2%–94,38%), hòa 1/50, đối thủ đỏ thắng 12% (6/50, KTC 5,62%–23,8%), hòa 0/50, mô hình xanh thắng 88% (44/50, KTC 76,2%–94,38%), **thắng TB 88% (88/100, KTC 80,19%–93%) (Tốt hơn)**. [Benchmark chuẩn T4](../experiments/results/v09c_qmix_s1/benchmark.json) | Xem cột parent | 0.851 [Benchmark chuẩn](../experiments/results/v09c_qmix_s1/benchmark.json) | 0.939 [Benchmark chuẩn](../experiments/results/v09c_qmix_s1/benchmark.json) | 50.2 | **Ablation**. Thắng v01 và v04b, chưa phân biệt được với v05c, thua v08b khi đối đầu. Kết quả phụ thuộc đối thủ và không lặp lại ở seed 2 (v09d).<br>`v09a_vdn_rerun_s1`: đỏ thắng 22% (11/50, KTC 12,75%–35,24%), hòa 3/50, đối thủ đỏ thắng 54% (27/50, KTC 40,4%–67,03%), hòa 2/50, mô hình xanh thắng 42% (21/50, KTC 29,38%–55,77%), **thắng TB 32% (32/100, KTC 23,67%–41,66%) (Kém hơn)**. [Đấu chéo, cùng seed train 1](../experiments/results/v09_cross/benchmark.json)<br>`v04b_mappo_league`: đỏ thắng 84% (42/50, KTC 71,49%–91,66%), hòa 1/50, đối thủ đỏ thắng 10% (5/50, KTC 4,35%–21,36%), hòa 0/50, mô hình xanh thắng 90% (45/50, KTC 78,64%–95,65%), **thắng TB 87% (87/100, KTC 79,02%–92,24%) (Tốt hơn)**. [Đấu với MAPPO, CPU, seed 77000000](../experiments/results/v09c_qmix_s1/vs_mappo.json)<br>`v05c_mappo_league2`: đỏ thắng 58% (29/50, KTC 44,23%–70,62%), hòa 0/50, đối thủ đỏ thắng 40% (20/50, KTC 27,61%–53,82%), hòa 0/50, mô hình xanh thắng 60% (30/50, KTC 46,18%–72,39%), **thắng TB 59% (59/100, KTC 49,2%–68,13%) (Chưa phân biệt được)**. [Đấu với MAPPO, CPU, seed 77000000](../experiments/results/v09c_qmix_s1/vs_mappo.json)<br>`v08b_mappo_lg3`: đỏ thắng 18% (9/50, KTC 9,77%–30,8%), hòa 0/50, đối thủ đỏ thắng 74% (37/50, KTC 60,45%–84,13%), hòa 0/50, mô hình xanh thắng 26% (13/50, KTC 15,87%–39,55%), **thắng TB 22% (22/100, KTC 15%–31,07%) (Kém hơn)**. [Đấu với MAPPO, CPU, seed 77000000](../experiments/results/v09c_qmix_s1/vs_mappo.json) | Lặp seed ở v09d và thử bỏ loss phụ ở v09e. |
| [`v09d_qmix_s2`](../experiments/configs/v09d_qmix_s2.json) · 1 seed train: 2 | Một lần QMIX cùng pipeline chưa phản ánh độ nhạy theo seed. | mixer QMIX thay phép cộng | `v02_vdn`: đỏ thắng 22% (11/50, KTC 12,75%–35,24%), hòa 0/50, đối thủ đỏ thắng 66% (33/50, KTC 52,15%–77,56%), hòa 2/50, mô hình xanh thắng 30% (15/50, KTC 19,1%–43,75%), **thắng TB 26% (26/100, KTC 18,4%–35,37%) (Kém hơn)**. [Benchmark chuẩn T4](../experiments/results/v09d_qmix_s2/benchmark.json) | Xem cột parent | 0.706 [Benchmark chuẩn](../experiments/results/v09d_qmix_s2/benchmark.json) | 0.890 [Benchmark chuẩn](../experiments/results/v09d_qmix_s2/benchmark.json) | 50.13 | **Ablation**. Chênh lệch theo seed lớn, chưa có kết luận về lợi thế thuật toán trước đối thủ chung.<br>`v09b_vdn_rerun_s2`: đỏ thắng 18% (9/50, KTC 9,77%–30,8%), hòa 0/50, đối thủ đỏ thắng 90% (45/50, KTC 78,64%–95,65%), hòa 0/50, mô hình xanh thắng 10% (5/50, KTC 4,35%–21,36%), **thắng TB 14% (14/100, KTC 8,53%–22,14%) (Kém hơn)**. [Đấu chéo, cùng seed train 2](../experiments/results/v09_cross/benchmark.json) | Lặp thêm seed để kiểm tra độ ổn định của mixer. |
| [`v09a_vdn_rerun_s1`](../experiments/configs/v09a_vdn_rerun_s1.json) · 1 seed train: 1 | Một lần train v02 chưa cho thấy độ dao động. | Chạy lại cấu hình v02 với seed 1 | `v02_vdn`: đỏ thắng 38% (19/50, KTC 25,86%–51,85%), hòa 0/50, đối thủ đỏ thắng 46% (23/50, KTC 32,97%–59,6%), hòa 0/50, mô hình xanh thắng 54% (27/50, KTC 40,4%–67,03%), **thắng TB 46% (46/100, KTC 36,56%–55,74%) (Chưa phân biệt được)**. [Benchmark chuẩn T4](../experiments/results/v09a_vdn_rerun_s1/benchmark.json) | Xem cột parent | 0.804 [Benchmark chuẩn](../experiments/results/v09a_vdn_rerun_s1/benchmark.json) | 0.948 [Benchmark chuẩn](../experiments/results/v09a_vdn_rerun_s1/benchmark.json) | 50.11 | **Ablation**. Cùng quy trình v02, train lại từ đầu. | Đối chiếu seed 2 và mixer QMIX cùng seed. |
| [`v09e_qmix_noown_s1`](../experiments/configs/v09e_qmix_noown_s1.json) · 1 seed train: 1 | Chưa cô lập tác động của loss riêng từng agent. | Đặt own_loss=0 | `v09c_qmix_s1`: chưa đo | đỏ thắng 0% (0/50, KTC 0%–7,13%), hòa 0/50, đối thủ đỏ thắng 100% (50/50, KTC 92,87%–100%), hòa 0/50, mô hình xanh thắng 0% (0/50, KTC 0%–7,13%), **thắng TB 0% (0/100, KTC 0%–3,7%) (Kém hơn)**. [Benchmark chuẩn T4](../experiments/results/v09e_qmix_noown_s1/benchmark.json) | 0.045 [Benchmark chuẩn](../experiments/results/v09e_qmix_noown_s1/benchmark.json) | 0.145 [Benchmark chuẩn](../experiments/results/v09e_qmix_noown_s1/benchmark.json) | 50.09 | **Ablation**. Bỏ own_loss làm QMIX sụp ở seed 1: thắng 0% trước bot, base, v01 và v02. Cuối self-play, trận kéo dài 500 lượt và không hạ được quân nào. Mới có 1 seed. | Chưa chạy VDN với own_loss=0, nên chưa kết luận chỉ QMIX cần loss riêng. |
| [`v09b_vdn_rerun_s2`](../experiments/configs/v09b_vdn_rerun_s2.json) · 1 seed train: 2 | Chưa biết kết quả v02 thay đổi ra sao theo seed. | Chạy lại cấu hình v02 với seed 2 | `v02_vdn`: đỏ thắng 64% (32/50, KTC 50,14%–75,86%), hòa 0/50, đối thủ đỏ thắng 34% (17/50, KTC 22,44%–47,85%), hòa 1/50, mô hình xanh thắng 64% (32/50, KTC 50,14%–75,86%), **thắng TB 64% (64/100, KTC 54,24%–72,73%) (Tốt hơn)**. [Benchmark chuẩn T4](../experiments/results/v09b_vdn_rerun_s2/benchmark.json) | Xem cột parent | 0.823 [Benchmark chuẩn](../experiments/results/v09b_vdn_rerun_s2/benchmark.json) | 0.934 [Benchmark chuẩn](../experiments/results/v09b_vdn_rerun_s2/benchmark.json) | 50.1 | **Ablation**. Mức thắng v01 khác lớn so với v09a. | Tăng số seed độc lập trước khi kết luận về thuật toán. |

## Quan hệ ý tưởng và trọng số

Sơ đồ này dùng quan hệ trong config. Nét liền là `parent`; nét đứt là `init_from` khác parent.

```mermaid
flowchart TD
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
        v09e_qmix_noown_s1["v09e_qmix_noown_s1"]:::ablation
    end
    v00d_vdn_hard35_old --> v00e_vdn_tau003_avg
    v00e_vdn_tau003_avg --> v02_vdn
    v02_vdn --> v09c_qmix_s1
    v02_vdn --> v09d_qmix_s2
    v02_vdn --> v09a_vdn_rerun_s1
    v09c_qmix_s1 --> v09e_qmix_noown_s1
    v02_vdn --> v09b_vdn_rerun_s2
    classDef adopted fill:#c9f2d6,stroke:#555,color:#111
    classDef candidate fill:#ffdf9b,stroke:#555,color:#111
    classDef rejected fill:#f4cccc,stroke:#555,color:#111
    classDef over_budget fill:#f9d1ab,stroke:#555,color:#111
    classDef pool fill:#d9e7f7,stroke:#555,color:#111
    classDef ablation fill:#e3d4f2,stroke:#555,color:#111
    classDef planned fill:#dddddd,stroke:#555,color:#111
```
