"""Rebuild the English HW3 report with ReportLab, using the packaged run evidence."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
def load(path):
    return json.loads((ROOT/path).read_text(encoding='utf8'))
summary = load('FAR_Trans/session3_plus/evidence_v2/summary.json')
june = summary['folds']['teaching']['2021-06-01']
v1 = load('FAR_Trans/session3_plus/evidence/2021-06-01_100.json')['metrics']
check = load('support/verified_june.json')
timing = load('support/blend_timing.json')
commit = (ROOT/'support/experiment_commit.txt').read_text().strip()
ink, teal, gray = '#182D34', '#086661', '#47616D'
story = []
def text(s, size=10.3, leading=15, face='Helvetica', color=ink, after=7, before=0):
    story.append(Paragraph(s, ParagraphStyle('p',fontName=face,fontSize=size,leading=leading,
                                              textColor=colors.HexColor(color),spaceAfter=after,spaceBefore=before)))
def title(s): text(s,23,27,'Helvetica-Bold',ink,13)
def section(s): text(s,13,16,'Helvetica-Bold',teal,5,5)
def small(s): text(s,9,12,'Helvetica',gray,6)
def table(rows,widths):
    t=Table(rows,colWidths=widths,hAlign='LEFT',repeatRows=1)
    t.setStyle(TableStyle([
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTNAME',(0,1),(-1,-1),'Helvetica'),
        ('FONTSIZE',(0,0),(-1,-1),9.6),('BACKGROUND',(0,0),(-1,0),colors.HexColor(teal)),
        ('TEXTCOLOR',(0,0),(-1,0),colors.white),('TEXTCOLOR',(0,1),(-1,-1),colors.HexColor(ink)),
        ('ALIGN',(1,0),(-1,-1),'RIGHT'),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#EDF5F3'),colors.white]),
        ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
    story.extend([t,Spacer(1,6)])
def fmt(v): return f'{v:.4f}'
def row(name, scores): return [name,fmt(scores['ndcg_at_10']),fmt(scores['ndcg_at_10_nonempty'])]
def start(s):
    story.append(PageBreak())
    title(s)

title('From shuffled LLM reranking to purchase-history ranking on FAR-Trans')
text('Ilya  /  Team bikini bottom  /  Individual HW3 experiment report',11,15,'Helvetica-Bold',teal,4)
small('Team repository: github.com/SpeakerMax/far-trans-bikini-bottom<br/>Packaged experiment commit (local): '+commit)
section('Abstract')
text('The team tested whether combining three shuffled Qwen rankings improves future-purchase recommendations. Its reported three-block mean nDCG@10 was 0.0021 for one pass and 0.0011 for Borda aggregation. I then evaluated a classical alternative against the same June teaching task. An ensemble of two gradient-boosted classifiers scored <b>0.0341</b> across 100 users, up from 0.0319 for the previous full-catalog classifier. I reproduced the ensemble score on Windows. On three later 2,000-user cohorts, the ensemble averaged 0.0351 and the previous classifier averaged 0.0339.')
section('Introduction and related work')
text('FAR-Trans records financial transactions and the assets customers bought [1]. We rank ten eligible assets for each customer and evaluate subsequent purchases. A listwise LLM can use the same candidate descriptions and user history to change the order of a supplied list [2]. The team used Qwen as a <b>ranker</b>. Its original content-based filter (CBF) supplied 50 candidates per user. The follow-up asks how much accuracy those candidates permit and what a transaction-trained ranker can recover across the catalog.')
section('Original experiment: one pass versus three')
text('The team shuffled the candidate list within each block. The one-pass control used the first Qwen ranking. The three-pass arm aggregated positions across three shuffled rankings with Borda. Comparing these two arms within the same block keeps retrieval fixed. Below are the values reported for the earlier team run.')
table([['June nDCG@10, all users','Block A','Block B','Block C','Mean'],['Qwen, one pass','0.0063','0.0000','0.0000','0.0021'],['Qwen, three passes + Borda','0.0033','0.0000','0.0000','0.0011']],[196,69,69,69,63])
text('Aggregation lowered the reported mean. Both arms scored below the original CBF ordering (0.0201). The historical Qwen outputs were unavailable for this edition, so per-buyer scores, parsing failures and fallback counts could not be independently audited. The package supplies row-level predictions for the classical comparisons.')
start('Method and June results')
section('Evaluation protocol')
text('We selected 100 customers with prior purchases by the course starter\'s deterministic hash of user ID. Eligibility, features and purchase history use records strictly before 1 June 2021. Binary relevance covers distinct eligible assets bought from 1 June through 30 June, with repeats allowed. The starter retained 767 eligible assets. Eleven users bought 18 distinct customer-asset pairs. Each of the 89 users with empty truth contributed zero, giving a maximum possible cohort mean of 0.1100.')
section('Training and scoring')
text('The previous classifier used four 2020 snapshots and features describing recency, frequency, category preference and demand. We trained the new models on ten 2020 snapshots with completed 30-day label windows. They add regularized item-to-item co-purchase weights, buy and sell activity, price changes over 7, 30 and 90 days, and intervals between repeat purchases. Training retained 30,420 positives among 1,185,387 sampled pairs. Previously bought and popular items were retained. Other negatives were sampled at 6% and weighted by the inverse sampling probability.')
text('The ensemble averages probabilities from two histogram gradient-boosted classifiers (15 leaves / 130 iterations and 31 leaves / 180 iterations). It sorts all eligible assets and returns ten. A separately tested half-yearly model refits each January and July using the previous six quarter-start snapshots and features for transitions after a buy or sale.')
section('Matched June comparison')
tab=[['Method and candidate pool','All 100 users','11 buyers']]
for name,key in [('Popularity','popularity'),('CBF (initial order)','cbf'),('Latest buy','latest_buy'),('Latest buy or sell','latest_buy_or_sell')]:
    tab.append(row(name,june[key]))
for name, data in [('Previous classifier, CBF top 50',v1['boosted_cbf50']),('Ensemble, CBF top 50',june['fixed_history_selected_cbf50']),('Previous classifier, full catalog',june['previous']),('Half-yearly model, full catalog',june['refresh']),('Ensemble, full catalog',june['blend'])]:
    tab.append(row(name,data))
table(tab,[260,103,103])
text('The full-catalog ensemble gained 0.0022 absolute (7.0% relative, computed before rounding) over the previous classifier. In the original CBF pool, that classifier remained stronger at 0.0298 versus 0.0284. This reversal matters when choosing the candidate policy for HW4.')
start('Model selection and later-month checks')
text('We chose among five configurations using the mean over seven earlier public development windows. Four windows in 2021 used 1,000 customers each, and three in 2022 used 2,000 each. The half-yearly model led at 0.0729, followed by the ensemble at 0.0715 and the previous classifier at 0.0709. The ensemble won the fixed-history comparison. June 2021 was evaluated retrospectively because some selection windows came later.')
section('Three subsequent windows')
table([['2022 cutoff','Buyers / 2,000','Latest buy','Previous','Half-yearly','Ensemble']]+
      [[d,m['blend']['nonempty_truth_users']]+[fmt(m[k]['ndcg_at_10']) for k in ('latest_buy','previous','refresh','blend')]
       for d,m in summary['folds']['holdout'].items()]+
      [['Mean','']+[fmt(summary['holdout_means'][k]) for k in ('latest_buy','previous','refresh','blend')]],
      [90,88,71,68,76,73])
text('The ensemble improved on the previous classifier in all three months. The mean paired gain was +0.0011 (95% customer-cluster bootstrap interval +0.0001 to +0.0021). This resamples 2,017 customers across 6,000 customer-months. The ensemble\'s advantage over the half-yearly model was +0.0006 with an interval spanning zero (-0.0003 to +0.0016). The results support testing the ensemble on a fresh period.')
section('Ablation and failure analysis')
text('Restricting the same ensemble scorer to CBF\'s original top 50 lowered June nDCG@10 from 0.0341 to 0.0284. CBF retrieved 6 of the 18 future purchase pairs. Even perfect ordering inside that pool could reach only 0.0492. Over the full catalog, the ensemble retrieved at least one purchase for 7 of 11 buyers and missed all purchases for the other four.')
text('For customer ending 0C00, the only purchase was GRS281003004. It was absent from the original CBF top 50. The full-catalog ensemble could score the asset but also left it outside the top ten. The same zero score therefore arose both from limited retrieval and from ranking.')
section('Worked metric check')
text('Customer ending 9ED5 bought six eligible assets. Four appeared at ranks 1, 2, 5 and 8. With binary relevance, DCG@10 = 1 + 1/log2(3) + 1/log2(6) + 1/log2(9) = 2.3332. An ideal top six gives 3.3047, so nDCG@10 = <b>0.7060</b>. The bundled verification script checks the result against both the raw labels and the course scorer.')
start('Individual contribution and handoff to HW4')
section('Personal verification')
text('I ran the full-catalog ensemble on my Windows computer using the project instructions. On the June teaching cohort of 100 users, my run reproduced <b>0.0341 mean nDCG@10</b> to four decimal places. This was my individual verification of the new result. The archived prediction file contains 1,000 rows, ten per user. A separate automated check against the released purchase labels gives 0.0340957159 overall and 0.3099610540 among the 11 buyers.')
section('Team work and remaining decision')
text('Maxim\'s earlier report supplied the team\'s Qwen comparison. My role in this extension was to reproduce the ensemble result and check what the improvement means on the assigned teaching cohort. For HW4 I would carry forward the <b>ensemble for full-catalog prediction</b>. This choice uses the later public checks. The half-yearly model was the winner under the original seven-window selection rule and remains the software default. If the official comparison fixes the original CBF top 50, the previous boosted scorer is the strongest of these June variants. The final selection depends on the course protocol.')
section('Reproducibility and AI usage disclosure')
text('Codex implemented the classical models and evaluation scripts, ran the Linux experiments, checked the archived predictions and helped draft this report. I personally ran the Windows verification. The Qwen comparison uses previously reported numbers. The extension used no additional Qwen inference.')
text(f"The timed ensemble reproduction used CPython 3.12 on a single CPU thread (AMD EPYC 9V74, Linux x86-64). Preparing the training pairs and fitting both models took {timing['fit_with_training_data_seconds']:.1f} s. June snapshot preparation took {timing['evaluation_preparation_seconds']:.1f} s. Ranking the 100 users took {timing['ranking_seconds']:.2f} s. The rerun reproduced all 1,000 exported rows. These timings apply to the Linux rerun.")
small('Windows entry point for the reported ensemble: predict_windows.cmd --cutoff 2021-06-01 --users 100 --method blend. The package includes the pinned course scorer [3], per-user scores, run settings, input hashes and code snapshot. The official final benchmark remains outstanding.')
section('References')
small('[1] Sanz-Cruzado, J., Droukas, N., and McCreadie, R. (2024). FAR-Trans: An Investment Dataset for Financial Asset Recommendation. arXiv:2407.08692. Dataset DOI: 10.5525/gla.researchdata.1658.')
small('[2] Hou, Y. et al. (2024). Large Language Models are Zero-Shot Rankers for Recommender Systems. ECIR. arXiv:2305.08845.')
small('[3] Jin, J. S. FAR-Trans course starter, dryjins/RecSys-LLMs, commit f6850861ea20a51e1fb018ee4e5f840c2ac759e0. HW3 teaching protocol in support/homework3.md.')
def decoration(c,doc):
    w,h=A4
    c.setFillColor(colors.HexColor(teal));c.setFont('Helvetica-Bold',8)
    c.drawString(50,h-37,'FAR-TRANS   /   SESSION 3')
    c.setFillColor(colors.HexColor(gray));c.setFont('Helvetica',8);c.drawRightString(w-50,h-37,'Machine Learning and Recommender Systems')
    c.setStrokeColor(colors.HexColor('#C5D4D2'));c.line(50,h-45,w-50,h-45);c.line(50,39,w-50,39)
    c.drawString(50,26,'bikini bottom   /   Development evaluation');c.drawRightString(w-50,26,str(doc.page))
SimpleDocTemplate(str(ROOT/'HW3_report.pdf'),pagesize=A4,leftMargin=49,rightMargin=49,
    topMargin=57,bottomMargin=51,title='From shuffled LLM reranking to purchase-history ranking on FAR-Trans',author='Ilya').build(story,onFirstPage=decoration,onLaterPages=decoration)
