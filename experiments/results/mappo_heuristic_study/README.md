# MAPPO với heuristic cố định và snapshot self-play

Ba run Kaggle dùng cùng seed huấn luyện cho từng setting (Easy 123, Hard 456), khởi tạo mới và train khoảng 25 phút Easy + 30 phút Hard. Heuristic có `low_hp=0.4` và `odds=0.8`. Bản trộn chọn heuristic hoặc snapshot của chính lần chạy theo xác suất 50/50 mỗi episode. Random và Staff Base dùng để đánh giá sau train.

| Cấu hình | Kết quả chính thức | Từng trận bổ sung | Checkpoint Easy / Hard | Nguồn Kaggle |
|---|---|---|---|---|
| Heuristic cố định, tắt mask | [JSON](fixed/official.json) | [CSV](fixed/held_out_episodes.csv) | [Easy](../../../models/mappo_heuristic_study/fixed_easy.pt) · [Hard](../../../models/mappo_heuristic_study/fixed_hard.pt) | [Notebook](https://www.kaggle.com/code/tantranmanh/battle-zones-mappo-vs-heuristic-20261201) |
| Heuristic cố định, bật mask | [JSON](fixed_mask/official.json) | [CSV](fixed_mask/held_out_episodes.csv) | [Easy](../../../models/mappo_heuristic_study/fixed_mask_easy.pt) · [Hard](../../../models/mappo_heuristic_study/fixed_mask_hard.pt) | [Notebook](https://www.kaggle.com/code/tantranmanh/battle-zones-mappo-action-mask-20261201) |
| 50% heuristic, 50% snapshot self-play | [JSON](mix_50_50/official.json) | [CSV](mix_50_50/held_out_episodes.csv) | [Easy](../../../models/mappo_heuristic_study/mix_50_50_easy.pt) · [Hard](../../../models/mappo_heuristic_study/mix_50_50_hard.pt) | [Notebook](https://www.kaggle.com/code/tantranmanh/battle-zones-mappo-opponent-mix-phase10) |

JSON chính thức giữ cấu hình train, thời gian, SHA-256 của Staff Base và các kết quả Easy → Easy, Hard → Hard, Easy → Hard trước Random và Staff Base. Đánh giá chính thức dùng seed bắt đầu `20261216`, với policy MAPPO cầm đỏ. Đánh giá bổ sung dùng seed `20261217`–`20261241` và chơi cả hai phía với Staff Base.

Các so sánh đã lưu gồm [heuristic cố định với self-play đời trước](fixed/vs_earlier_self_play.json), [bật/tắt mask trên các seed bổ sung](fixed_mask/vs_fixed_held_out.json) và [bản trộn với heuristic cố định trên bộ chính thức](mix_50_50/vs_fixed_official.json) và [bộ bổ sung](mix_50_50/vs_fixed_held_out.json). Mỗi cấu hình có một seed huấn luyện cho mỗi setting. Khoảng tin cậy trong các JSON ghép cặp phản ánh biến động theo seed đánh giá.

[Xem bảng so sánh Hard trên leaderboard](../../LEADERBOARD.md#mappo-train-với-heuristic--đánh-giá-hard).
