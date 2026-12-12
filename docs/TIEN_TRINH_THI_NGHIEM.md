# Tiến trình thí nghiệm Battle Field

**Đây là thứ tự trình bày theo sức mạnh trong phạm vi dữ liệu đã đo.** Thứ tự thời gian và quan hệ kế thừa trọng số được mô tả riêng. Một số bậc là mốc chẩn đoán hoặc bản chính thức cùng công thức, với thứ tự sức mạnh chưa xác định.

Tự sinh bằng `python experiments/timeline.py`.

## Tóm tắt

- [Value-based](TIEN_TRINH_VALUE_BASED.md). VDN cấu hình cũ, bước chẩn đoán τ=0,1, τ=0,03 và v02 đã nộp. QMIX đồng đội là mốc ngoài, còn các lượt v09 là đối chứng.
- [Policy-based](TIEN_TRINH_POLICY_BASED.md). Từ x01c và MAPPO nối tiếp đến v01 đã nộp, rồi các lượt league. v05c mạnh nhất trong mạch chính MAPPO và vượt 60 phút; v08b là ứng viên trong 60 phút.

## So sánh hai nhánh

So sánh checkpoint đã nộp v01 và v02. Hard → Hard trước Staff Base lấy từ Subtask A, cầm đỏ với 50 trận mỗi checkpoint và seed bắt đầu `20261216`. Hai cột S dùng nguồn riêng đã ghi trong bảng.

| Nhánh | Bản nộp | Trước Staff Base H→H, cầm đỏ | Mất quân H→H | S heuristic | S base H→H | Phút train |
|---|---|---|---:|---|---|---:|
| Value-based | `v02_vdn` | 100% (50/50, KTC 92,87%–100%) [Subtask A](../experiments/results/v02_vdn/results_A.json) | 39,8% | 0.830 [Bộ 5 heuristic](../experiments/results/v02_vdn/heuristic_50.json) | 0.960 [Subtask A](../experiments/results/v02_vdn/results_A.json) | 50.2 |
| Policy-based | `v01_mappo` | 100% (50/50, KTC 92,87%–100%) [Subtask A](../experiments/results/v01_mappo/results_A.json) | 25,63% | 0.912 [Bộ 5 heuristic](../experiments/results/v01_mappo/heuristic_50.json) | 0.973 [Subtask A](../experiments/results/v01_mappo/results_A.json) | 55.3 |

League mới được thử ở policy-based trong tập thí nghiệm này. Bảng mô tả hai checkpoint cụ thể. Một seed train mỗi checkpoint và các quy trình train khác nhau giới hạn kết luận ở hai bản đã nộp.

## QMIX v09c gặp MAPPO

Hard, 50 trận mỗi phía, seed bản đồ bắt đầu `77000000`, suy luận trên CPU. v09c là checkpoint QMIX tốt hơn trong hai seed train đã chạy.

| Đối thủ MAPPO | v09c cầm đỏ thắng | Đối thủ cầm đỏ thắng | v09c cầm xanh thắng | v09c thắng TB |
|---|---|---|---|---|
| `v01_mappo` | 54% (27/50, KTC 40,4%–67,03%) | 20% (10/50, KTC 11,24%–33,04%) | 72% (36/50, KTC 58,33%–82,53%) | **thắng TB 63% (63/100, KTC 53,22%–71,82%) (Tốt hơn)** |
| `v04b_mappo_league` | 84% (42/50, KTC 71,49%–91,66%) | 10% (5/50, KTC 4,35%–21,36%) | 90% (45/50, KTC 78,64%–95,65%) | **thắng TB 87% (87/100, KTC 79,02%–92,24%) (Tốt hơn)** |
| `v05c_mappo_league2` | 58% (29/50, KTC 44,23%–70,62%) | 40% (20/50, KTC 27,61%–53,82%) | 60% (30/50, KTC 46,18%–72,39%) | **thắng TB 59% (59/100, KTC 49,2%–68,13%) (Chưa phân biệt được)** |
| `v08b_mappo_lg3` | 18% (9/50, KTC 9,77%–30,8%) | 74% (37/50, KTC 60,45%–84,13%) | 26% (13/50, KTC 15,87%–39,55%) | **thắng TB 22% (22/100, KTC 15%–31,07%) (Kém hơn)** |

[JSON 400 trận](../experiments/results/v09c_qmix_s1/vs_mappo.json)

- **Trước v01:** benchmark T4 với seed bản đồ khác cho kết quả cùng chiều. đỏ thắng 62% (31/50, KTC 48,15%–74,14%), hòa 5/50, đối thủ đỏ thắng 28% (14/50, KTC 17,47%–41,67%), hòa 5/50, mô hình xanh thắng 62% (31/50, KTC 48,15%–74,14%), **thắng TB 62% (62/100, KTC 52,21%–70,9%) (Tốt hơn)**. [Benchmark chuẩn T4](../experiments/results/v09c_qmix_s1/benchmark.json)
- **Thứ hạng không bắc cầu.** v05c thắng v08b và v08b thắng v09c, còn v09c và v05c chưa phân biệt được. Cần đánh giá trên nhiều đối thủ thay vì một thứ hạng duy nhất.
- **Chưa phải kết luận QMIX tốt hơn MAPPO.** v09d cùng công thức nhưng seed 2 cho kết quả trước v01: đỏ thắng 42% (21/50, KTC 29,38%–55,77%), hòa 0/50, đối thủ đỏ thắng 64% (32/50, KTC 50,14%–75,86%), hòa 0/50, mô hình xanh thắng 36% (18/50, KTC 24,14%–49,86%), **thắng TB 39% (39/100, KTC 30,02%–48,8%) (Kém hơn)**. [Benchmark chuẩn T4](../experiments/results/v09d_qmix_s2/benchmark.json). v09c cũng có S heuristic thấp hơn v01 và mất nhiều quân hơn trước Staff Base, dù S heuristic của hai bản đến từ hai lượt đo khác seed. Bản nộp giữ nguyên.
