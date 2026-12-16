# Round 4B 交接｜Diffusion Policy 時序取樣實驗

**160k 成功 41/50（82%），與 V3 持平。** 100k 多成功 1 回合。單一 seed 的結果不足以證明學習效率或泛化能力提升。

| 步數 | V3 | V4B | 原失敗轉成功 | 原成功轉失敗 |
|---|---:|---:|---:|---:|
| 100k | 36/50（72%） | 37/50（74%） | 7 | 6 |
| 160k | 41/50（82%） | 41/50（82%） | 6 | 6 |

## 改了什麼

第三輪觀察到示範包含停頓。為固定示範場景及節省重錄成本，沿用 [V3 資料](https://huggingface.co/datasets/YoyoWu/cup_stacking_v3) 的 282 集、218,550 幀，保留 State Machine、影像、連續動作和模型架構。未載入 V3 權重。刻意改變的是訓練取樣方式。硬體由 V3 RTX 4090 換為 RTX 6000 Ada，仍可能有數值差異。

- 取樣起點每集 768 個，合計 216,576 個。以 0 起算，完整動作窗為 t−1 至 t+14。
- 只在 Phase 1、4 內部（171–284、451–584）篩選。要求連續 15 次轉換的最大關節角速度低於 0.05 rad/s、夾爪總開度變化低於 0.1 mm/幀，藍杯各軸位置範圍的向量長度小於 1 mm，且七軸指令各自範圍小於 0.01 rad。
- 每輪在每集隨機替換約一半候選起點，額度給 285–354、615–714 的抓取及放置區間。整段 Phase 6 都保留。自訂 sampler 在訓練程序內替換原取樣器，不改套件檔案。
- 六輪離線取樣模擬中，候選占比從 5.97% 降到 2.99%，關鍵區間取樣次數增加約 13.5%。這是取樣統計，不能當作成功率增幅。組員補充診斷指出搬運掉杯占 5/9，尚無證據證明停頓造成失敗。

## 評估與解讀

使用助教修正後的環境，seed 42、4 個平行環境、50 回合。四份紀錄逐回合的初始 factors 一致。160k 救回 ID 8、11、15、28、30、49，新增失敗 1、18、26、34、39、45，仍失敗 16、19、47。ID 從 0 起算。

| 初始水平杯距 | V3 160k | V4B 160k |
|---|---:|---:|
| 小於 25 cm | 21/30 | 24/30 |
| 至少 25 cm | 20/20 | 17/20 |

25 cm 為看過 V3 結果後選的探索性分界。下輪建議保留兩個模型，先做多 seed 配對驗證及搬運失敗分析。不能只依近距離分組宣稱整體改善。

## 模型與交接

[Hugging Face 模型庫](https://huggingface.co/YoyoWu/diffusion_cup_v4b) 根目錄為 160k，子目錄 checkpoint-100000 為 100k。兩者各有 training_state。以下在 [組員 fork](https://github.com/yoyo-hyw/physical-ai26-course-project/tree/main/round4_results) 根目錄執行，需有課程的 .venv、.venv-sim，訓練用 LeRobot 0.4.4。實驗原始碼基準 d12d991。先以全新路徑還原，避免混用舊檔案。

```bash
source .venv/bin/activate
export REV=d007fbf36549fa87e1db0b4eee75df5dfd37ba60
python - <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path
import os,shutil
src=Path(snapshot_download('YoyoWu/diffusion_cup_v4b',revision=os.environ['REV']))
for n,root in [('160000',src),('100000',src/'checkpoint-100000')]:
    ck=Path('models/r4b')/n
    dest=ck/'pretrained_model'
    dest.mkdir(parents=True,exist_ok=False)
    for f in root.iterdir():
        if f.suffix in ('.safetensors','.json') and f.is_file(): shutil.copy2(f,dest/f.name)
    shutil.copytree(root/'training_state',ck/'training_state')
PY
# 只做評估時不需要下載示範資料。改成 100000 可評估 100k。
( source scripts/sim_env.sh && python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-diffusion --policy_checkpoint_path=models/r4b/160000/pretrained_model --device=cuda --enable_cameras --headless --eval_rounds=50 --num_envs=4 --seed=42 )
```

### 續訓或從頭重現

```bash
source .venv/bin/activate
hf download YoyoWu/cup_stacking_v3 --repo-type dataset --revision e7d9b1d8fe1e977c32768219e209bf7bb7cda5e0 --local-dir datasets/YoyoWu/cup_stacking_v3
# 續訓範例，180k 是新的總步數，非本輪成績
python round4_results/round4B/sampler_b.py --config_path=models/r4b/160000/pretrained_model/train_config.json --resume=true --steps=180000 --output_dir=outputs/train/r4b_continue
```

若從頭重現，下載資料後在乾淨工作目錄依序執行下列指令。訓練 seed 1000、batch 8、初始 lr 1e-4、cosine、warmup 500、n_obs_steps 2、horizon 16、n_action_steps 8。200 步試跑獨立，正式從頭 100k，再接自己的 checkpoint 到 160k。

```bash
bash round4_results/round4B/train.sh smoke
bash round4_results/round4B/train.sh first
bash round4_results/round4B/train.sh resume
```

本次成績見同目錄 paired.csv（1 成功、0 失敗）、兩份 rollout.jsonl 與 summary.json。round4B/sampling.csv 是離線統計，reproduce.py 需另裝 duckdb，請在 round4B 目錄傳入原始 Parquet 路徑。續訓範例尚未在全新主機實跑。

