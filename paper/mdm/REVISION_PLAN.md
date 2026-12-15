# MDM 修订状态（Supplement 清理）

**主文** `main.pdf`（19 页）· **补充** `supplement.pdf`（17 页，S 编号）

## 本回合

1. **重画 DCA**（`dca_clinical.png`）：Platt-NPI / Platt-GBM + 正确 treat-all/none；CC 与 IPCW 两版
2. **IPCW NLL 表**：报告 $w_{\max}^{\mathrm{raw}}{=}1.11$（与 DCA 一致）；G 含删失；I-SPY1 改为 complete-case only
3. **Transport 分解表**加回；标题改为 illustrative transport stress test
4. **删冲突旧内容**：decision-curve anchoring、旧功效图、正文表重复、公开 commit hash
5. **S 编号 + 审稿索引**；TRIPOD 指向正文；§3.3 写入 $p_t{=}0.15$

## 重跑

```bash
python3 experiments/plot_dca_mdm.py
python3 experiments/run_mdm_ipcw_nll_sens.py
bash paper/mdm/build.sh
```
