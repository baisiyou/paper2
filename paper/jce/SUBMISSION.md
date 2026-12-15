# Journal of Clinical Epidemiology — 投稿包

**目标刊：** [Journal of Clinical Epidemiology](https://www.jclinepi.com/)（Elsevier；**订阅通道无 APC**，勿选 gold OA）  
**投稿入口：** https://www.editorialmanager.com/jcepi  
**Guide for Authors：** https://www.elsevier.com/journals/journal-of-clinical-epidemiology/0895-4356/guide-for-authors  
**最后更新：** 2026-12-14（修订：IPCW GBSG、同 incumbent 对比、门控模拟、closed testing/Riley、METABRIC flow/baseline）

**审稿：** single anonymized（主文可含作者信息；非 MDM 双盲）。

---

## 硬限制（Original Research）

| 项 | 上限 |
|----|------|
| 正文词数 | **3,000**（不含摘要/参考文献/表图说明） |
| 摘要 | 350；结构：Introduction/Background · Methods · Results · Discussion |
| 表 / 图 | 各 ≤5（多出的进 Supplement） |
| 参考文献 | ≤100 |
| Highlights | 另传；3–5 条，每条 ≤85 字符（含空格） |
| What is new? | 主文摘要下 3–5 点 |

---

## 上传文件

| 文件 | EM 类型建议 | 说明 |
|------|-------------|------|
| `main.pdf` / `main.tex` | Manuscript | 含作者、What is new、正文、声明 |
| `supplement.pdf` | Supplementary material | 含 protocol amendments 等 |
| `cover_letter.txt` | Cover letter | 说明与 clinical epidemiology methods 的关系；披露前刊 desk reject |
| `highlights.txt` | Highlights | 必传单独文件 |
| `title_page.pdf` | 可选 Title page | 通讯信息备份 |
| `tripod_checklist.tex`→PDF | Checklist | TRIPOD+AI（建议） |
| Figure PNGs | Figure | `../figures/governance_workflow.png`, `evsi_curve.png` |

Elsevier 也可用 **Your Paper Your Way**（初稿 PDF 整包）；录用后再按版式拆源文件。

---

## 编译

```bash
cd paper/jce
./build.sh
```

投稿前核对正文词数 ≤3000、主文表 ≤5。

---

## 前刊状态（封面信已写）

| 期刊 | 稿号 | 结果 |
|------|------|------|
| JAMIA | amiajnl-2026-020594 | scope desk-reject |
| Medical Decision Making | MDM-26-1069 | Immediate Reject（读者匹配） |
| medRxiv | MEDRXIV/2026/361243 | 初筛拒收（不阻塞 JCE） |

**不要再投** JAMIA 主刊或 MDM（同稿小改）。

---

## 关键词建议（1–7）

prognostic models; model updating; calibration; breast cancer; sample size; net benefit; validation
