# JAMIA 投稿清单

**期刊:** Journal of the American Medical Informatics Association  
**类型:** Research and Applications  
**入口:** [ScholarOne — JAMIA](https://mc.manuscriptcentral.com/jamia)

## 本仓库文件

| 文件 | 用途 |
|------|------|
| `main.tex` | 主文（JAMIA 结构，4 表 + 2 图） |
| `supplement.tex` | 补充材料（原 appendix + 额外表图） |
| `cover_letter.txt` | Cover letter 草稿 |
| `SUBMISSION.md` | 本清单 |

## 编译

```bash
cd paper/jamia
tectonic main.tex
tectonic supplement.tex
```

**注意:** JAMIA 要求 **Word 双行距** 投稿。可用 Pandoc 转换：

```bash
pandoc main.tex -o jamia_main.docx --bibliography=../references.bib
```

上传前在 Word 中：双倍行距、表嵌入正文首次引用处、图单独上传。

## 主文 vs 当前 `paper/main.tex`

| 项目 | CHIL/MLHC 版 (`main.tex`) | JAMIA 版 (`jamia/main.tex`) |
|------|---------------------------|------------------------------|
| 篇幅 | ~40 页 + 大附录 | ~8–10 页主文 + Supplement |
| 摘要 | 非结构化 | **Objective / M&M / Results / Discussion / Conclusion** |
| 理论证明 | 正文 + 附录 | 全部移至 Supplement |
| 主文表格 | 16+ | **4**（clinical, o3, soft repeats, action recovery） |
| 主文图片 | 8 | **2**（ladder, action recovery） |
| 叙事重心 | ML 方法 + 负结果 | **临床信息学：何时拒绝换模型** |

## 投稿前必做

- [ ] 替换 `cover_letter.txt` 与 `main.tex` 中的邮箱、GitHub URL
- [ ] 确认 structured abstract **≤250 词**（当前草稿约 240 词）
- [ ] 主文 **≤4000 词**（不含参考文献）；用 Word 字数统计复核
- [ ] 每张图 legend 下加 **alt text**（JAMIA 要求）
- [ ] Title page：5 个以内 keywords（已在主文）
- [ ] Ethics / Data availability / Competing interests / Funding / CRediT（已在 `Required statements`）
- [ ] 参考文献改为 **Vancouver 顺序编码**（ScholarOne 可选；或与 `plainnat` 核对后手工调整）
- [ ] 删除或匿名化可识别信息（若双盲审稿）
- [ ] Supplement 在 ScholarOne 选 **Supplementary File**

## JAMIA 定位话术（cover letter 已用）

1. **Informatics contribution:** 可部署的 recoverability audit，不是新架构  
2. **Rigorous evaluation:** 多队列 + repeated splits + null calibration + simulator  
3. **Clinical relevance:** refusal 是合理临床决策；hard gate 无 discrimination；soft COMBINE 仅 preliminary  

## desk reject 风险（主动规避）

- 不要写成 “我们做了一个新 router 性能更好”
- 强调 **evaluation framework + safe deployment semantics**
- 明确 public data、可复现 manifest
- 负面结果（全队列 refuse）作为 **主要发现** 写进 Abstract Results

## AMIA 会员

JAMIA 全文通常需 **AMIA 会员** 阅读；投稿不要求会员，录用后推广可考虑加入。
