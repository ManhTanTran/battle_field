# Tiến trình thí nghiệm Battle Field

**Đây là thứ tự trình bày theo sức mạnh trong phạm vi dữ liệu đã đo.** Thứ tự thời gian và quan hệ kế thừa trọng số được mô tả riêng. Một số bậc là mốc chẩn đoán hoặc bản chính thức cùng công thức, với thứ tự sức mạnh chưa xác định.

Tự sinh bằng `python experiments/timeline.py`.

## Tóm tắt

- [Value-based](TIEN_TRINH_VALUE_BASED.md). VDN cấu hình cũ, bước chẩn đoán τ=0,1, τ=0,03 và v02 đã nộp. QMIX đồng đội là mốc ngoài, còn các lượt v09 là đối chứng.
- [Policy-based](TIEN_TRINH_POLICY_BASED.md). Từ x01c và MAPPO nối tiếp đến v01 đã nộp, rồi các lượt league. v05c mạnh nhất trong chuỗi đối đầu đã đo và vượt 60 phút; v08b là ứng viên trong 60 phút.

## So sánh hai nhánh

So sánh checkpoint đã nộp v01 và v02. Hard → Hard trước Staff Base lấy từ Subtask A, cầm đỏ với 50 trận mỗi checkpoint và seed bắt đầu `20261216`. Hai cột S dùng nguồn riêng đã ghi trong bảng.

| Nhánh | Bản nộp | Trước Staff Base H→H, cầm đỏ | Mất quân H→H | S heuristic | S base H→H | Phút train |
|---|---|---|---:|---|---|---:|
| Value-based | `v02_vdn` | 100% (50/50, KTC 92,87%–100%) [Subtask A](../experiments/results/v02_vdn/results_A.json) | 39,8% | 0.830 [Bộ 5 heuristic](../experiments/results/v02_vdn/heuristic_50.json) | 0.960 [Subtask A](../experiments/results/v02_vdn/results_A.json) | 50.2 |
| Policy-based | `v01_mappo` | 100% (50/50, KTC 92,87%–100%) [Subtask A](../experiments/results/v01_mappo/results_A.json) | 25,63% | 0.912 [Bộ 5 heuristic](../experiments/results/v01_mappo/heuristic_50.json) | 0.973 [Subtask A](../experiments/results/v01_mappo/results_A.json) | 55.3 |

League mới được thử ở policy-based trong tập thí nghiệm này. Bảng mô tả hai checkpoint cụ thể. Một seed train mỗi checkpoint và các quy trình train khác nhau giới hạn kết luận ở hai bản đã nộp.
