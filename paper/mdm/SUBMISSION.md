# Medical Decision Making — 投稿包

**目标刊：** [Medical Decision Making](https://journals.sagepub.com/home/mdm)（SAGE；**投稿/发表无 APC**，勿选 SAGE Choice OA）  
**投稿入口：** https://mc.manuscriptcentral.com/mdm  
**编辑部：** mdm-journal@umich.edu  
**最后更新：** 2026-09-13

**费用提醒：** 标准发表免费。可选 SAGE Choice OA ≈ \$4400；彩色印刷另收费。本包默认不开 OA、图用灰度可读。

---

## ScholarOne 必传 4 个文件（双盲）

| # | 文件 | ScholarOne 类型 | 内容 |
|---|------|-----------------|------|
| 1 | `title_page.pdf` | Title Page | 作者、单位、通讯、字数 |
| 2 | `statements_declarations.pdf` | Title Page | Ack + Ethics/COI/Funding/Data |
| 3 | `anonymized_info.pdf` | Title Page | 从正文删去的可识别信息 |
| 4 | `main.pdf` | Main Document | **匿名**正文 + Highlights |
| — | `supplement.pdf` | Supplemental File | 补充材料 |
| — | `authorship_form.pdf` | Title Page / Extra | ICMJE 作者贡献表（建议上传） |
| — | `cover_letter.txt` | Cover Letter | 投稿信 |
| — | ICMJE DOI form（每位作者） | 按系统提示 | https://www.icmje.org/disclosure-of-interest/ |

TeX 源文件同名；编译产物见下方。

---

## 目录文件

```
paper/mdm/
  title_page.tex              # 可识别标题页
  statements_declarations.tex # 声明页
  anonymized_info.tex         # 匿名化摘除信息
  authorship_form.tex / .pdf   # ICMJE authorship + CRediT
  main.tex / main.pdf         # 匿名主文
  supplement.tex              # 补充
  cover_letter.txt
  SUBMISSION.md               # 本清单
  build.sh                    # 一键编译全部 PDF
  export_docx.sh              # 可选 Word
  tripod_checklist.tex
  vancouver.csl
```

---

## Authorship form（投稿时）

MDM 遵循 **ICMJE 四条**。仓库已备：

- `authorship_form.tex` → `./build.sh` 生成 `authorship_form.pdf`
- 内容：作者顺序、ICMJE 确认、CRediT 表、签名栏、AI 披露

**作者（sole）：** Rubing Zhang · `baisiyou@gmail.com` · Vanier College, Montreal, Quebec, Canada

**你还需手动完成：**
1. 在 `authorship_form.pdf` 上签名（或电子签）并上传  
2. 在 https://www.icmje.org/disclosure-of-interest/ 填 **Disclosure of Interest**，保存 PDF（不要提交给 ICMJE 网站）  
3. ScholarOne 作者步骤里填通讯作者 **ORCID**（强烈建议）  
4. 学位按实际补到 title page / authorship form（可选）

ScholarOne 通常也会在网页上再问一遍 authorship；纸质/PDF 表用作备份与签名记录。

---

## 编译

```bash
cd paper/mdm
./build.sh
```

---

## 投稿前检查

| # | 项 | 状态 |
|---|----|------|
| 1 | 主文无作者姓名/邮箱/GitHub | ✅ 已匿名 |
| 2 | Highlights 2–4 条 | ✅ |
| 3 | 结构化摘要 + Limitations | ✅ |
| 4 | Introduction / Methods / Results / Discussion | ✅ |
| 5 | 正文末 Ack + Statements 占位 | ✅ |
| 6 | ORCID（通讯作者） | ✅ 0000-0002-2391-3289 |
| 7 | 学位写全（title page） | 🟡 按实际补 |
| 8 | Zenodo DOI | ❌ 可录用后再补 |
| 9 | 唯一作者信息 | ✅ Rubing Zhang / Vanier / baisiyou@gmail.com |

---

## 与前刊关系

- JAMIA `amiajnl-2026-020594`：scope desk-reject（已写入 cover letter / anonymized_info）
- DPR：曾准备过 OA 付费包（`paper/jamia/`）；**MDM Immediate Reject (MDM-26-1069)**；现主投见 `paper/jce/`（Journal of Clinical Epidemiology）
- medRxiv：曾初筛拒；不阻塞 MDM（接受 preprint）

---

## ScholarOne 关键词建议

**Application areas：** oncology / breast cancer; prognosis; clinical prediction  
**Methodology：** decision analysis; prediction models; calibration; uncertainty; simulation

## 2026-09-13 reader-facing rewrite

Addressed pre-submission review: plain-language abstract/Highlights; expanded RECALIBRATE narrative; horizon dichotomization note; MLP asymmetry justification; power-extrapolation + MDM classification-variable discussion; cover letter reframed around recalibrate-vs-replace.
