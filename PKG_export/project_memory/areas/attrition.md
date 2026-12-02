---
name: attrition
description: PKG customer (deposit) attrition model and app — current work with new data and the 2026-12-02 presentation
sources: [chat]
aliases: [customer attrition, attrition model, attrition app, deposit attrition]
---

- [stated] 2026-12-01: working on customer attrition with the new data (periodicity, network and geo metrics, plus cash and product data) and rebuilding the attrition app for a presentation on 2026-12-02; weighing whether to fold it into the universal predictor or reuse the previous notebooks with the new data
- [stated] Per TM, a customer has left PNC when its revenue (possibly pxv; column not yet decided) goes to zero and stays zero; wants to bring this definition into the next attrition model version, after the current model 6 run
- [stated] asked to keep in mind for the app and the next version (2026-12-01): Haseeb Khawaja (SVP, Data Science Innovation C&IB) relayed Alicia's feedback — what Mike and Holly need to see. Immediate focus: (1) current alerts within one Corporate and one Commercial TMO portfolio, with monthly volume and repeated alerts; (2) separate genuine early warnings from cases where the money is already leaving; (3) precision, recall, lead time and balance remaining (% of normal) by lead-time range; (4) which signal groups fire first and how signals progress as attrition nears; (5) three simple examples — an early warning, a late but high-confidence alert, a false positive or internal movement; (6) explore TM revenue data with Engin to refine the attrition definition and see whether it improves early warning. Haseeb: don't rebuild the whole model immediately; answer the portfolio and lead-time questions with the current model while evaluating revenue data in parallel
- [stated] A teammate at the RM meeting noted RMs prefer to be notified when a client crosses a probability threshold rather than having their calls reordered by a ranked list (app design input)
