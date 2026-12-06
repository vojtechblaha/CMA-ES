"""Reproducible Czech OOD report from existing summary CSVs; no experiment reruns."""
from __future__ import annotations

import hashlib
import html
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'ood_report_v2'
EXCLUDED = ('tinytla_original', 'tinytla_2025')
PROFILES = {
    'coco-noiseless': {'ppd': 100, 'classification_heads': ['mlp', 'random_forest']},
    'coco-noisy': {'ppd': 20, 'classification_heads': ['mlp', 'random_forest']},
    'synthetic': {'ppd': 20, 'classification_heads': ['mlp', 'rbf_svm']},
}
METRICS = {
    'ood_mean_cls_bal_acc': ('Celková balanced accuracy', 'BAL', False),
    'ood_mean_cls_acc': ('Celková accuracy', 'ACC', False),
    'ood_mean_reg_nrmse': ('Celková regresní chyba', 'REG', True),
    'ood_group_bal_acc': ('BBOB skupina: balanced accuracy', 'GROUP BAL', False),
    'ood_group_acc': ('BBOB skupina: accuracy', 'GROUP ACC', False),
    'ood_future_cls_acc': ('Budoucí zlepšení: accuracy', 'FUTURE ACC', False),
    'ood_future_reg_nrmse': ('Budoucí zlepšení: NRMSE', 'FUTURE REG', True),
    'ood_landscape_cls_acc': ('Vlastnosti krajiny: accuracy', 'LAND ACC', False),
}
EXPECTED = {'coco-noiseless': 24, 'coco-noisy': 30, 'synthetic': 200}
E = html.escape


def fmt(v, reg=False):
    if pd.isna(v):
        return '—'
    if reg:
        return (f'{v:.3e}' if abs(v) >= 10000 else f'{v:.5f}').replace('.', ',')
    return f'{100*v:.2f} %'.replace('.', ',')


def table(headers, rows, cls=''):
    return '<div class="scroll"><table class="'+cls+'"><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def heads(m, ds):
    return ['rbf_svm'] if METRICS[m][2] else PROFILES[ds]['classification_heads']


def selected(g, m, head):
    col = 'regression_head' if METRICS[m][2] else 'classification_head'
    ds = g.dataset.iloc[0]
    return g[(g.ppd == PROFILES[ds]['ppd']) & (g[col] == head) & (g.use_cmaes_values == ('future' in m))].dropna(subset=[m]).copy()


def best_per_approach(g, m, complete=False):
    """Select on the metric over the full available search grid, independently per method."""
    z = g.dropna(subset=[m]).copy()
    if complete:
        z = z[z.n_holdouts == EXPECTED[g.dataset.iloc[0]]]
    rows = []
    for _, candidates in z.groupby('approach', sort=True):
        ordered = candidates.sort_values(
            [m, 'n_holdouts', 'ppd', 'classification_head', 'regression_head', 'use_cmaes_values', 'probe_signature'],
            ascending=[METRICS[m][2], False, True, True, True, True, True], kind='stable')
        winner = ordered.iloc[0].copy()
        winner['candidate_n'] = len(candidates)
        winner['tie_n'] = int((candidates[m] == winner[m]).sum())
        rows.append(winner)
    result = pd.DataFrame(rows)
    if not result.empty:
        result['rank'] = result[m].rank(ascending=METRICS[m][2], method='min').astype(int)
        result = result.sort_values(['rank', 'approach'])
    return result


def config_text(row):
    return (f'ppd={int(row.ppd)}; cls={E(row.classification_head)}; '
            f'reg={E(row.regression_head)}; CMA-ES={bool(row.use_cmaes_values)}')


def plot_best(best, complete, m, expected):
    reg = METRICS[m][2]
    order = best.approach.tolist()
    full = complete.set_index('approach')
    scale = 1 if reg else 100
    fig, ax = plt.subplots(figsize=(14, 6.6))
    y = np.arange(len(best))
    ax.scatter(best[m]*scale, y-.1, color='#126d80', s=45, label='Nejlepší dostupné nastavení')
    vals = [full.loc[ap, m]*scale if ap in full.index else np.nan for ap in order]
    ax.scatter(vals, y+.1, color='#db8a28', marker='D', s=28, label='Nejlepší nastavení s úplnými holdouty')
    partial = np.flatnonzero(best.n_holdouts.to_numpy() < expected)
    ax.scatter(best.iloc[partial][m]*scale, y[partial]-.1, marker='x', color='#a32921', s=70, label='Neúplné pokrytí')
    ax.set_yticks(y, order, fontsize=9)
    ax.set_ylim(len(order)-.2, -.8)
    ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis='x', alpha=.18)
    ax.set_title('Každá metoda při svém nejlepším nalezeném nastavení', loc='left', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('NRMSE ↓' if reg else 'Přesnost (%) ↑')
    if not reg:
        ax.set_xlim(0,100)
    ax.legend(loc='upper left',bbox_to_anchor=(0,-.13),ncol=3,frameon=False,fontsize=8)
    fig.tight_layout()
    buf=io.StringIO()
    fig.savefig(buf,format='svg',metadata={'Date':None})
    plt.close(fig)
    svg=buf.getvalue()
    return svg[svg.index('<svg'):]


def aggregate(g, m, expected):
    rows = []
    for approach, z in g.groupby('approach', sort=True):
        z = z.dropna(subset=[m])
        if z.empty:
            continue
        v = z[m]
        full = z[z.n_holdouts == expected]
        rows.append(dict(approach=approach, mean=v.mean(), median=v.median(), std=v.std(),
                         q25=v.quantile(.25), q75=v.quantile(.75), min=v.min(), max=v.max(),
                         n=len(z), full_n=len(full), hold_min=int(z.n_holdouts.min()),
                         hold_max=int(z.n_holdouts.max()), full_mean=full[m].mean()))
    a = pd.DataFrame(rows)
    if not a.empty:
        a['rank'] = a['mean'].rank(ascending=METRICS[m][2], method='min').astype(int)
        a = a.sort_values(['rank', 'approach'])
    return a


def win(z, col, reg):
    z = z.dropna(subset=[col])
    return None if z.empty else z.sort_values([col, 'approach'], ascending=[reg, True]).iloc[0]


def describe_win(row, col, reg, expected=None):
    if row is None:
        return 'Nedostupné'
    s = '<b>'+E(row.approach)+'</b><br>'+fmt(row[col], reg)
    if expected:
        n = int(row.n_holdouts)
        s += f' <span class="{"ok" if n == expected else "partial"}">[{n}/{expected}]</span>'
    return s


def plot_metric(a, selections, m, ds, expected):
    reg = METRICS[m][2]
    order = a.approach.tolist()
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2), gridspec_kw={'width_ratios': [1, 1.05]})
    fig.patch.set_facecolor('#ffffff')
    scale = 1 if reg else 100
    left, right = axes
    aa = a.set_index('approach').loc[order]
    left.hlines(y, aa.q25*scale, aa.q75*scale, color='#ccd6df', linewidth=5, label='25.–75. percentil')
    left.scatter(aa['mean']*scale, y, color='#126d80', s=35, zorder=3, label='Průměr')
    left.scatter(aa['median']*scale, y, color='#db8a28', marker='|', s=100, zorder=4, label='Medián')
    left.set_yticks(y, order, fontsize=8)
    left.invert_yaxis()
    left.set_title('Všechna dostupná nastavení', loc='left', fontsize=11, fontweight='bold')
    left.legend(fontsize=8, loc='upper left', bbox_to_anchor=(0, -.16), ncol=3, frameon=False)
    colors = ['#126d80', '#ba4a69']
    for i, (head, z) in enumerate(selections.items()):
        zz = z.set_index('approach')
        offsets = y + (i-.5)*.21 if len(selections) == 2 else y
        vals = [zz.loc[ap, m]*scale if ap in zz.index else np.nan for ap in order]
        right.scatter(vals, offsets, label=head, color=colors[i], s=34)
        partial = [k for k, ap in enumerate(order) if ap in zz.index and zz.loc[ap, 'n_holdouts'] < expected]
        right.scatter([vals[k] for k in partial], [offsets[k] for k in partial], marker='x', s=65, color='#a32921', linewidths=1.2)
    right.set_yticks(y, ['']*len(y))
    right.invert_yaxis()
    right.set_title(f'ppd={PROFILES[ds]["ppd"]} • CMA-ES '+('True' if 'future' in m else 'False'), loc='left', fontsize=11, fontweight='bold')
    right.legend(fontsize=8, loc='upper left', bbox_to_anchor=(0, -.16), ncol=2, frameon=False)
    for ax in axes:
        ax.set_ylim(len(order)-.2, -.8)
        ax.grid(axis='x', alpha=.18)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.set_xlabel('NRMSE ↓ (logaritmická osa)' if reg else 'Přesnost (%) ↑', fontsize=9)
        if reg:
            ax.set_xscale('log')
        else:
            ax.set_xlim(0, 100)
    fig.suptitle(METRICS[m][0], x=.03, ha='left', fontsize=14, fontweight='bold')
    fig.tight_layout(rect=[0, .03, 1, .95])
    buf = io.StringIO()
    fig.savefig(buf, format='svg', metadata={'Date': None})
    plt.close(fig)
    svg = buf.getvalue()
    return svg[svg.index('<svg'):]


def metric_notes(ds, m):
    notes = {
        'ood_mean_cls_bal_acc': 'Každá zastoupená třída má stejnou váhu uvnitř cíle; cíle mají následně stejnou váhu. Vstupní skóre vzniklo ze sloučených matic záměn přes holdouty. Průměr zde v reportu je až další průměr přes konfigurace.',
        'ood_mean_cls_acc': 'Běžná accuracy může těžit z častějších tříd. Čtěte společně s balanced accuracy; vysoká accuracy sama nezaručuje rozpoznávání vzácných tříd.',
        'ood_mean_reg_nrmse': 'NRMSE je RMSE dělená trénovací směrodatnou odchylkou cíle. Není to procentní chyba. U COCO se hodnotí log10(1 + normalizované budoucí zlepšení), u synthetic devět vlastností krajiny.',
        'ood_group_bal_acc': 'Jediná úloha: rozpoznání pěti BBOB skupin. Balanced accuracy vyvažuje třídy po sloučení holdoutů. U neúplného pokrytí mohou některé skupiny chybět a průměr může zahrnovat méně tříd.',
        'ood_group_acc': 'Jediná úloha: podíl správně rozpoznaných BBOB skupin, bez vyvažování četností. V noisy datasetu mají skupiny rozdílné zastoupení funkcí.',
        'ood_future_cls_acc': 'Průměr přes pět čtyřtřídních předpovědí budoucího zlepšení. Horizonty 5d, 10d, 20d, 50d a 100d znamenají při d=5 dalších 25, 50, 100, 250 a 500 vyhodnocení. Třídy používají hranice normalizovaného zlepšení 10⁻⁴, 10⁻² a 10⁻¹.',
        'ood_future_reg_nrmse': 'Průměr NRMSE přes stejných pět horizontů. V každém vstupním COCO řádku se rovná mean_reg_nrmse. Zde se filtrované výsledky liší, protože future vyžaduje CMA-ES=True, zatímco mean_reg vyžaduje False.',
        'ood_landscape_cls_acc': 'U COCO průměr pěti úloh: BBOB skupina a čtyři binární příznaky skupiny. Tyto úlohy jsou vzájemně provázané a jejich modely jsou trénovány samostatně. Vyšší hodnota než group_acc neznamená lepší určení přesné skupiny.',
    }
    text = notes[m]
    if ds == 'synthetic':
        if m in ['ood_mean_cls_acc', 'ood_landscape_cls_acc']:
            text += ' U synthetic jde o čtyři binární cíle: separabilita, multimodální složka, členitá (rugged) složka a šum; mean_cls_acc a landscape_cls_acc jsou totožné.'
        if m == 'ood_mean_cls_bal_acc':
            text += ' Synthetic zahrnuje čtyři binární cíle, COCO deset klasifikačních cílů; absolutní skóre proto nejsou přímým porovnáním obtížnosti datasetů.'
    return text


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT/'results/summary.csv'
    df = pd.read_csv(source)
    source_rows = len(df)
    df = df[~df.approach.isin(EXCLUDED)].copy()
    assert not df.approach.str.contains('tinytla', case=False).any()
    assert df.approach.nunique() == 15
    assert set(df.use_cmaes_values.unique()) <= {True, False}
    assert df.dimension.nunique() == 1 and df.dimension.iloc[0] == 5
    assert df.seed.nunique() == 1 and df.seed.iloc[0] == 42
    assert (df.classification_head == df.regression_head).all()
    keys = ['dataset', 'dataset_variant', 'approach', 'dimension', 'ppd', 'classification_head', 'regression_head', 'use_cmaes_values', 'seed', 'probe_signature']
    assert not df.duplicated(keys).any()
    coco = df[df.dataset.str.startswith('coco')]
    assert np.allclose(coco.ood_mean_reg_nrmse, coco.ood_future_reg_nrmse)
    assert np.allclose(coco.ood_mean_cls_acc, (coco.ood_landscape_cls_acc+coco.ood_future_cls_acc)/2)
    syn = df[df.dataset == 'synthetic']
    assert np.allclose(syn.ood_mean_cls_acc, syn.ood_landscape_cls_acc)
    audit = {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'source_rows': source_rows,
             'included_rows': len(df), 'excluded_approaches': EXCLUDED, 'profiles': PROFILES,
             'best_search': 'All available ppd, heads and CMA-ES flags, independently for each dataset / approach / metric.',
             'datasets': {}}
    body = ['''<header><div class="eyebrow">CMA-ES · LANDSCAPE EMBEDDINGS · VERZE 2 · 3. 11. 2026</div><h1>15 metod.<br>Tři pohledy na jejich výkon.</h1><p class="lead">Všechna nastavení, pevně zvolené parametry a nejlepší nalezená konfigurace každé metody. Obě metody TinyTLA jsou z celé analýzy vyřazeny.</p><div class="chips"><span>2 625 konfigurací</span><span>Dimenze 5</span><span>Seed 42</span><span>Noisy a synthetic: ppd 20</span></div></header>
<nav><a href="#prehled">Závěry</a><a href="#metodika">Metodika</a><a href="#coco-noiseless">COCO noiseless</a><a href="#coco-noisy">COCO noisy</a><a href="#synthetic">Synthetic</a><a href="#zdroje">Zdroje</a><button onclick="document.querySelectorAll('details').forEach(x=>x.open=true)">Rozbalit detaily</button><button onclick="document.querySelectorAll('details').forEach(x=>x.open=false)">Sbalit</button></nav>
<main><section id="prehled"><h2>Hlavní zjištění</h2><div class="cards">
<article><h3>COCO noiseless</h3><p>Napříč nastaveními vede <b>tabpfn_attention</b> v celkové klasifikaci a budoucí klasifikaci. <b>ELA</b> nejlépe rozpoznává BBOB skupinu. Nejnižší průměrnou regresní chybu má <b>deepela_medium_50d_r10</b>.</p><p>Při zadaných filtrech vede TabPFN attention s MLP v celkové balanced accuracy, ELA scaled s random forest v běžné accuracy a budoucí klasifikaci. Regrese s RBF SVM vychází nejlépe pro TabPFN attention.</p></article>
<article><h3>COCO noisy · ppd 20</h3><p>Napříč nastaveními vede <b>DeepELA medium</b> v celkové balanced accuracy a budoucí klasifikaci, <b>point_transformer_2022_supervised</b> v rozpoznávání skupin a vlastností krajiny.</p><p>Při nových filtrech dosahuje DeepELA medium + MLP balanced accuracy <b>56,19 %</b> a Point Transformer + MLP group balanced accuracy <b>40,89 %</b>. Oba výsledky jsou zároveň nejlepšími nalezenými hodnotami dané metriky v tomto datasetu (30/30 holdoutů).</p></article>
<article><h3>Synthetic · ppd 20</h3><p>Napříč nastaveními vede klasifikaci <b>TabPFN</b>, regresi <b>ELA</b>. S MLP při ppd 20 vítězí <b>tabpfn_attention_v2</b>: balanced accuracy <b>71,25 %</b> a accuracy <b>72,48 %</b>, obojí na 200/200 holdoutech.</p><p>Pro každou metodu navíc hledáme její nejlepší konfiguraci přes všechny rozpočty a modely. Cíle <b>group a future nejsou definované</b>; landscape accuracy je totožná s celkovou accuracy.</p></article></div>
<p class="note">Neexistuje jeden vítěz pro všechny úlohy. Pořadí se mění s cílem a následným modelem. Výsledky popisují uložené experimenty s jedním seedem; nepředstavují test statistické významnosti.</p></section>
<section id="metodika"><h2>Jak číst porovnání</h2><p><b>Všechna nastavení:</b> pro každou metodu počítám nevážený aritmetický průměr dostupných řádků summary.csv. Jeden řádek už agreguje holdouty dané konfigurace. Nevážím znovu počtem holdoutů. Vedle průměru jsou medián, směrodatná odchylka mezi konfiguracemi, kvartily, nejlepší a nejhorší hodnota a pokrytí. Směrodatná odchylka není interval spolehlivosti.</p>
<p><b>Vybraný experiment:</b> COCO noiseless: ppd=100, klasifikace MLP / random forest. COCO noisy: ppd=20, klasifikace MLP / random forest. Synthetic: ppd=20, klasifikace MLP / RBF SVM. Pro regresi všude RBF SVM. Modely porovnáváme <b>zvlášť</b>. Při dimenzi 5 znamená ppd 20 prvních 100 vyhodnocení a ppd 100 prvních 500 vyhodnocení.</p>
<p>Jen metriky future používají v pevném filtru use_cmaes_values=True, všechny ostatní False. Synthetic má pouze variantu False. Obě modelové hlavy mají ve zdrojových datech vždy stejný typ; vedlejší hlava tedy nezavádí další volný parametr. Pro daný filtr je nejvýše jeden řádek na metodu.</p>
<p><b>Nejlepší nastavení každé metody (část C):</b> pro každou kombinaci dataset × metoda × metrika hledáme maximum accuracy nebo minimum NRMSE přes <b>všechna dostupná ppd, všechny modelové hlavy a obě dostupné varianty CMA-ES</b>. Pevné filtry části B zde neplatí. U COCO má každá metoda 70 kandidátů (5 ppd × 7 dvojic modelů × 2 varianty CMA-ES), u synthetic 35. Vítězná konfigurace se může lišit pro každou metriku. Tabulka ukazuje konkrétní nastavení, pokrytí, počet kandidátů a také nejlepší alternativu s úplnými holdouty.</p>
<p class="note">„Nejlepší“ znamená nejlepší <b>nalezený</b> výsledek v uložené experimentální mřížce, nikoli teoretické optimum. Výběr podle stejného OOD skóre je zpětný výběr na testovacích výsledcích, takže výsledek může být optimistický a není nezávislým potvrzením po ladění. Při přesné shodě skóre preferujeme více holdoutů, pak menší ppd a dále deterministické pořadí názvů modelů, CMA-ES a podpisu; počet shod uvádíme.</p>
<p><b>Pokrytí:</b> úplné znamená 24/24, 30/30 nebo 200/200 holdoutů. Neúplná skóre ponechávám v hlavním srovnání a viditelně označuji. Přidávám vítěze pouze mezi úplnými výsledky a citlivost celkového pořadí po vyřazení neúplných řádků. Toto vyřazení ale může změnit zastoupení nastavení; není náhradou přepočtu na společných funkcích.</p>
<p><b>Interpretace:</b> všechny klasifikační hodnoty jsou v procentech, vyšší je lepší. NRMSE je bezrozměrná, nižší je lepší. Extrémní regrese neodstraňuji ani neořezávám; grafy NRMSE mají logaritmickou osu. Velký rozdíl průměru a mediánu upozorňuje na nestabilní konfigurace.</p>
<p><b>Omezení:</b> k dispozici jsou agregované CSV, nikoli surové výsledky jednotlivých holdoutů. Nelze určit společný průnik testovaných funkcí u neúplných konfigurací ani dopočítat párovou nejistotu. U supervised embeddingů může následný model a rozpočet ovlivnit celkové pořadí; srovnání všech nastavení není izolovaný kauzální efekt reprezentace.</p>
<p><b>Duplicity metrik:</b> u COCO jsou mean_reg a future_reg totožné uvnitř stejného vstupního řádku. Filtry v části B je rozdělují podle CMA-ES; v části C jsou proto jejich nejlepší konfigurace opět totožné. U synthetic jsou mean_cls_acc a landscape_cls_acc totožné. Z těchto metrik nevytvářím souhrnné skóre ani počet nezávislých vítězství.</p></section>''']
    for ds, expected in EXPECTED.items():
        g = df[df.dataset == ds].copy()
        approaches = sorted(g.approach.unique())
        available = [m for m in METRICS if g[m].notna().any()]
        missing = [m for m in METRICS if m not in available]
        aggs = {m: aggregate(g, m, expected) for m in available}
        bests = {m: best_per_approach(g, m) for m in available}
        complete_bests = {m: best_per_approach(g, m, complete=True) for m in available}
        ppd = PROFILES[ds]['ppd']
        cls_heads = PROFILES[ds]['classification_heads']
        export = {'rows': len(g), 'expected_holdouts': expected, 'metrics': {}}
        audit['datasets'][ds] = export
        body.append(f'<section class="dataset" id="{ds}"><div class="eyebrow">DATASET</div><h2>{ds}</h2><p>{len(g):,} konfigurací · {len(approaches)} metod · úplné pokrytí {int((g.n_holdouts==expected).sum())}/{len(g)} konfigurací · očekáváno {expected} holdoutů na konfiguraci.</p>')
        if missing:
            body.append('<div class="note"><b>Nedefinované metriky:</b> '+', '.join('<code>'+m+'</code>' for m in missing)+'. Hodnoty nejsou nuly; tyto cíle dataset neobsahuje.</div>')
        body.append(f'<p class="note"><b>Pevný filtr tohoto datasetu:</b> ppd={ppd}; klasifikace {" / ".join(cls_heads)}; regrese rbf_svm; CMA-ES=True pro future, jinak False.</p>')
        body.append('<h3>Rychlý přehled vítězů</h3><p>První sloupec vybírá podle průměru všech nastavení. Prostřední sloupce podle pevného filtru. Poslední sloupec ukazuje nejlepší konfiguraci nalezenou v celé mřížce. V hranatých závorkách je pokrytí; detail všech 15 metod je níže.</p>')
        rows = []
        for m in METRICS:
            if m not in available:
                rows.append([f'<code>{m}</code>', 'Nedefinováno', '—', '—', '—', '—'])
                continue
            reg = METRICS[m][2]
            aa = aggs[m]
            cells = [f'<a href="#{ds}-{m}">{METRICS[m][1]}</a>', describe_win(win(aa, 'mean', reg), 'mean', reg)]
            for head, role in [(cls_heads[0], 'cls'), (cls_heads[1], 'cls'), ('rbf_svm', 'reg')]:
                cells.append(describe_win(win(selected(g,m,head), m, reg), m, reg, expected) if reg == (role=='reg') else '—')
            cells.append(describe_win(win(bests[m], m, reg), m, reg, expected))
            rows.append(cells)
        body.append(table(['Metrika', 'A · Nejlepší průměr', f'B · Klasifikace {cls_heads[0]}', f'B · Klasifikace {cls_heads[1]}', 'B · Regrese RBF SVM', 'C · Nejlepší konfigurace'], rows))
        body.append('<h3>Všechny metody vedle sebe</h3><p>Průměry všech dostupných nastavení. Číslo v závorce je pořadí v dané metrice. Pořadí neurčuje statistickou významnost rozdílu.</p>')
        matrix = []
        for ap in approaches:
            z = g[g.approach==ap]
            row = [f'<code>{ap}</code>', str(len(z)), f'{int((z.n_holdouts==expected).sum())}/{len(z)}']
            for m in available:
                a = aggs[m].set_index('approach').loc[ap]
                row.append(f'{fmt(a["mean"],METRICS[m][2])} <small>({int(a["rank"])})</small>')
            matrix.append(row)
        body.append(table(['Metoda', 'Konfigurací', 'Úplných']+[METRICS[m][1] for m in available], matrix, 'matrix'))
        body.append('<h3>Každá metoda při svém nejlepším nastavení</h3><p>Každá buňka je maximum/minimum přes všechny konfigurace dané metody, nezávisle pro danou metriku. Číslo v závorce je pořadí. Červené × označuje neúplné holdouty. Konkrétní konfigurace a srovnání pouze úplných výsledků najdete v části C po rozbalení metriky.</p>')
        matrix = []
        for ap in approaches:
            row = [f'<code>{E(ap)}</code>']
            for m in available:
                r = bests[m].set_index('approach').loc[ap]
                mark = ' <span class="partial">×</span>' if r.n_holdouts < expected else ''
                row.append(f'{fmt(r[m], METRICS[m][2])} <small>({int(r["rank"])})</small>{mark}')
            matrix.append(row)
        body.append(table(['Metoda']+[METRICS[m][1] for m in available], matrix, 'matrix'))
        for m in available:
            title, short, reg = METRICS[m]
            aa = aggs[m]
            selections = {head: selected(g,m,head) for head in heads(m,ds)}
            assert all(not z.approach.duplicated().any() for z in selections.values())
            aw = win(aa, 'mean', reg)
            mw = win(aa, 'median', reg)
            fw = win(aa, 'full_mean', reg)
            metric_data = {'all_settings': aa.to_dict('records'), 'selected': {head: z[keys+['n_holdouts',m]].to_dict('records') for head,z in selections.items()}}
            best = bests[m]
            complete_best = complete_bests[m]
            best_cols = keys + ['n_holdouts', m, 'rank', 'candidate_n', 'tie_n']
            metric_data['best_per_approach'] = best[best_cols].to_dict('records')
            metric_data['best_complete_per_approach'] = complete_best[best_cols].to_dict('records')
            export['metrics'][m] = metric_data
            body.append(f'<details class="metric" id="{ds}-{m}"><summary><span>{title}</span><code>{m}</code><b>{"↓ NRMSE" if reg else "↑ %"}</b></summary><div class="detail"><p>{metric_notes(ds,m)}</p>')
            body.append(f'<p><b>Napříč nastaveními:</b> podle průměru vede {E(aw.approach)} ({fmt(aw["mean"],reg)}); podle mediánu {E(mw.approach)} ({fmt(mw["median"],reg)}). Po ponechání pouze úplných konfigurací vede {E(fw.approach)} ({fmt(fw["full_mean"],reg)}).</p>')
            if reg:
                worst = g.loc[g[m].idxmax()]
                body.append(f'<p class="note">Nejvyšší uložená chyba: <b>{fmt(worst[m],True)}</b>, metoda {E(worst.approach)}, ppd={int(worst.ppd)}, model {E(worst.regression_head)}, CMA-ES={worst.use_cmaes_values}, holdouty {int(worst.n_holdouts)}/{expected}. Průměr může být ovládnut několika takovými experimenty; medián proto uvádím vedle něj.</p>')
            body.append('<div class="chart">'+plot_metric(aa,selections,m,ds,expected)+'</div><p class="caption">Vlevo: průměr, medián a mezikvartilové rozpětí přes konfigurace. Vpravo: vybrané modely. Červené × označuje neúplné holdouty. Pořadí řádků odpovídá průměru vlevo.</p>')
            body.append('<h4>A · Všechna dostupná nastavení</h4>')
            rows = []
            for _, a in aa.iterrows():
                rows.append([int(a['rank']), '<code>'+E(a.approach)+'</code>',fmt(a['mean'],reg),fmt(a['median'],reg),fmt(a['std'],reg),fmt(a['min'] if reg else a['max'],reg),fmt(a['max'] if reg else a['min'],reg),int(a['n']),f'{int(a.full_n)}/{int(a["n"])}',f'{int(a.hold_min)}–{int(a.hold_max)}',fmt(a.full_mean,reg)])
            body.append(table(['#','Metoda','Průměr','Medián','SD¹','Nejlepší','Nejhorší','N','Úplných','Holdouty','Průměr úplných'],rows))
            body.append('<p class="caption">¹ SD mezi nastaveními; u klasifikace hodnotu čtěte v procentních bodech. Nejlepší/nejhorší označuje konfiguraci, nikoli jednotlivý holdout. N je počet konfigurací.</p>')
            body.append(f'<h4>B · ppd = {ppd}, CMA-ES = '+str('future' in m)+'</h4>')
            for head,z in selections.items():
                winner = win(z,m,reg)
                full = z[z.n_holdouts==expected]
                complete_winner = win(full,m,reg)
                absent = sorted(set(approaches)-set(z.approach))
                body.append(f'<p><b>{head}:</b> nejlepší dostupný výsledek: '+describe_win(winner,m,reg,expected)+'. Nejlepší s úplnými holdouty: '+describe_win(complete_winner,m,reg,expected)+f'. K dispozici {len(z)}/{len(approaches)} metod.</p>')
                if absent:
                    body.append('<p class="note">Chybějící experimenty pro tento filtr: '+', '.join(E(x) for x in absent)+'. Nejsou nahrazeny jiným nastavením.</p>')
                if len(z)>1:
                    sorted_z=z.sort_values([m,'approach'],ascending=[reg,True])
                    gap=abs(sorted_z.iloc[1][m]-sorted_z.iloc[0][m])
                    gaptext=f'{gap:.6f}' if reg else f'{100*gap:.3f} procentního bodu'
                    body.append(f'<p class="caption">Rozdíl mezi prvním a druhým dostupným výsledkem: {gaptext}. Bez výsledků jednotlivých holdoutů a dalších seedů nelze určit významnost tohoto rozdílu.</p>')
            rows=[]
            for ap in approaches:
                row=['<code>'+E(ap)+'</code>']
                for head,z in selections.items():
                    item=z[z.approach==ap]
                    if item.empty:
                        row += ['Nedostupné','—','—']
                    else:
                        r=item.iloc[0]
                        rank=int(z[m].rank(ascending=reg,method='min').loc[r.name])
                        n=int(r.n_holdouts)
                        row += [fmt(r[m],reg),rank,f'<span class="{"ok" if n==expected else "partial"}">{n}/{expected}</span>']
                if len(selections)==2:
                    l=selections[cls_heads[0]].set_index('approach'); r=selections[cls_heads[1]].set_index('approach')
                    row.append((f'{100*(r.loc[ap,m]-l.loc[ap,m]):+.2f} p. b.' if ap in l.index and ap in r.index else '—').replace('.',','))
                rows.append(row)
            headers=['Metoda']
            for head in selections:
                headers += [head,'Pořadí','Holdouty']
            if len(selections)==2:
                head_label = 'RBF SVM' if cls_heads[1]=='rbf_svm' else 'RF'
                headers+=[f'{head_label} − MLP']
                l=selections[cls_heads[0]].set_index('approach'); r=selections[cls_heads[1]].set_index('approach')
                common=l.index.intersection(r.index)
                common=[ap for ap in common if l.loc[ap,'n_holdouts']==expected and r.loc[ap,'n_holdouts']==expected]
                delta=np.array([r.loc[ap,m]-l.loc[ap,m] for ap in common])
                body.append(f'<p><b>{head_label} vs MLP na metodách s úplnými výsledky obou modelů:</b> {len(common)} párů; {head_label} je lepší v {int((delta>1e-12).sum())}, MLP v {int((delta < -1e-12).sum())}, shoda v {int((abs(delta)<=1e-12).sum())}. Průměr {head_label} − MLP = {100*delta.mean():+.2f} p. b. Jde o změnu následného modelu při stejných filtrech, nikoli vliv CMA-ES.</p>')
            body.append(table(headers,rows))
            body.append('<h4>C · Nejlepší nalezené nastavení každé metody</h4><p>Výběr je nezávislý pro každou metodu a metriku a používá celou dostupnou mřížku, včetně ppd a variant CMA-ES mimo pevný filtr B. Hodnoty jsou seřazeny podle nejlepšího dostupného skóre.</p>')
            bw = win(best,m,reg)
            cw = win(complete_best,m,reg)
            body.append('<p><b>Nejlepší dostupný výsledek:</b> '+describe_win(bw,m,reg,expected)+'; '+config_text(bw)+'.<br><b>Nejlepší výsledek s úplnými holdouty:</b> '+describe_win(cw,m,reg,expected)+'; '+config_text(cw)+'.</p>')
            body.append('<div class="chart">'+plot_best(best,complete_best,m,expected)+'</div>')
            for label, candidates in [('C1 · Nejlepší ze všech dostupných konfigurací', best),
                                      ('C2 · Nejlepší pouze z konfigurací s úplnými holdouty', complete_best)]:
                body.append('<h4>'+label+'</h4>')
                rows=[]
                for _,r in candidates.iterrows():
                    n=int(r.n_holdouts)
                    rows.append([int(r['rank']),f'<code>{E(r.approach)}</code>',fmt(r[m],reg),int(r.ppd),
                                 E(r.classification_head),str(bool(r.use_cmaes_values)),
                                 f'<span class="{"ok" if n==expected else "partial"}">{n}/{expected}</span>',
                                 int(r.candidate_n),int(r.tie_n)])
                body.append(table(['#','Metoda','Nejlepší skóre','ppd','Model (cls = reg)','CMA-ES','Holdouty','Kandidátů','Shod'],rows))
            body.append('<p class="caption">Pořadí úplných se počítá z nejlepších konfigurací s úplným pokrytím, nikoli pouze vyřazením neúplných vítězů. Počet shod je počet přesně shodných nejlepších skóre; při shodě je zobrazena jedna deterministicky zvolená konfigurace. Dimenze 5 a seed 42 platí pro všechny řádky. Podpisy konfigurací jsou v přiložených datech JSON.</p>')
            body.append('</div></details>')
        body.append('</section>')
    body.append('''<section id="zdroje"><h2>Zdroje a reprodukovatelnost</h2><p>Čísla byla znovu vypočtena z <a href="../summary.csv">results/summary.csv</a>. Původní reporty v <a href="../analysis/coco-noiseless/report.html">results/analysis</a> používají stejné souhrny. Detail jednotlivých cílů je v <a href="../summary_per_target.csv">summary_per_target.csv</a>.</p><ul>
<li><a href="../../src/landscape_embeddings/data/targets.py">targets.py</a>: definice COCO a synthetic cílů.</li>
<li><a href="../../src/landscape_embeddings/data/dataset.py">dataset.py</a>: prefix d × ppd a rozdělení instancí; OOD je celá vynechaná funkce.</li>
<li><a href="../../src/landscape_embeddings/data/future_improvement.py">future_improvement.py</a>: normalizované budoucí zlepšení.</li>
<li><a href="../../src/landscape_embeddings/metrics.py">metrics.py</a>: accuracy a NRMSE normalizované trénovací odchylkou.</li>
<li><a href="../../src/landscape_embeddings/result_aggregation.py">result_aggregation.py</a> a <a href="../../main_summarize_results.py">main_summarize_results.py</a>: sloučené matice záměn pro balanced accuracy a průměrování holdoutů.</li>
</ul><p>Strojově čitelné odvozené hodnoty, filtry, nejlepší konfigurace a SHA-256 vstupu: <a href="analysis_data.json">analysis_data.json</a>. Report vytvoří příkaz <code>python scripts/build_ood_report_v2.py</code>. Zdrojová data nebyla změněna; chybějící experimenty nebyly dopočítávány. Ze vstupních 2 958 konfigurací bylo vyřazeno všech 333 konfigurací obou metod TinyTLA.</p></section></main><footer>CMA-ES / OOD report v2 · 3. 11. 2026 · Jednotlivé grafy a tabulky jsou dostupné i bez připojení k internetu.</footer>''')
    css = '''*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:82px}body{margin:0;background:#f3f5f7;color:#182d3e;font-family:Segoe UI,Arial,sans-serif;font-size:15px;line-height:1.6}header{background:#102b3c;color:white;padding:58px max(28px,calc((100vw - 1320px)/2));}h1{font-size:48px;line-height:1.13;letter-spacing:-1.5px;margin:18px 0 24px}h2{font-size:30px;letter-spacing:-.6px;line-height:1.2;margin:8px 0 20px}h3{font-size:20px;margin:28px 0 10px}h4{font-size:18px;margin:26px 0 8px}.eyebrow{font-size:12px;letter-spacing:2px;font-weight:700;color:#52bcc9}.lead{font-size:19px;max-width:850px;color:#d0e0e8}.chips{display:flex;gap:12px;flex-wrap:wrap}.chips span{padding:6px 12px;border:1px solid #45606e;border-radius:20px;font-size:13px}nav{position:sticky;top:0;background:#fff;border-bottom:1px solid #d8e0e6;z-index:5;display:flex;gap:20px;align-items:center;flex-wrap:wrap;padding:12px 24px;font-size:13px}nav a{font-weight:600}a{color:#086c82;text-decoration:none}a:hover{text-decoration:underline}button{border:1px solid #ccd7e0;background:white;color:#24475c;padding:7px 10px;border-radius:5px;cursor:pointer}main{max-width:1440px;padding:24px;margin:auto}section{background:white;border:1px solid #dce4ea;border-radius:12px;padding:30px;margin-bottom:24px}.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}.cards article{padding:4px 22px 18px;background:#f4f8fa;border-top:3px solid #188394;border-radius:5px}.cards h3{margin-top:15px}.note{background:#fff7e9;border-left:4px solid #d99b34;padding:15px 18px;margin:18px 0}.scroll{overflow-x:auto;margin:16px 0}table{width:100%;border-collapse:collapse;font-size:13px;line-height:1.4}th{text-align:left;background:#eaf0f4;border-bottom:2px solid #cbd8e0;padding:12px 10px;white-space:nowrap}td{padding:10px;border-bottom:1px solid #e2e8ed;vertical-align:top}tbody tr:nth-child(even){background:#f7f9fb}td:not(:first-child){font-variant-numeric:tabular-nums}td code{white-space:nowrap;font-size:12px}code{font-family:Consolas,monospace;font-size:.9em;overflow-wrap:anywhere}.matrix{font-size:11.5px}.matrix td{white-space:nowrap;padding:9px 8px}.matrix small{color:#6f8290}.partial{color:#a32d21;font-weight:700}.ok{color:#24644f}.metric{border:1px solid #d7e1e8;border-radius:8px;margin:14px 0;overflow:hidden;scroll-margin-top:90px}.metric summary{display:flex;gap:15px;align-items:center;flex-wrap:wrap;padding:18px 20px;background:#f0f6f8;cursor:pointer}.metric summary span{font-size:17px;font-weight:650}.metric summary code{color:#607685}.metric summary b{margin-left:auto;color:#137589}.metric summary:before{content:'+';font-size:22px;color:#168196}.metric[open] summary:before{content:'−'}.detail{padding:10px 22px 25px}.chart svg{width:100%;height:auto;display:block}.caption{font-size:12px;color:#637788}footer{max-width:1440px;margin:auto;padding:0 24px 30px;color:#687b88;font-size:13px}@media(max-width:850px){.cards{grid-template-columns:1fr}h1{font-size:36px}main{padding:12px}section{padding:20px}nav{position:static;gap:12px}.detail{padding:10px}header{padding:35px 24px}}@media print{nav,button{display:none}body{background:white;font-size:10pt}header{padding:24px;color:#123;background:white}header .lead{color:#345}section{break-before:page;border:0;padding:0}details{break-inside:auto}summary{break-after:avoid}table{font-size:8pt}.cards{display:block}h1{font-size:30px}.note{background:#fff}.chart{break-inside:avoid}}'''
    js = """function reveal(){let id=decodeURIComponent(location.hash.slice(1));let el=document.getElementById(id);if(el&&el.tagName==='DETAILS'){el.open=true;setTimeout(()=>el.scrollIntoView(),50)}}window.addEventListener('hashchange',reveal);reveal();window.addEventListener('beforeprint',()=>document.querySelectorAll('details').forEach(x=>x.open=true));"""
    document='<!doctype html><html lang="cs"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CMA-ES · Kompletní OOD analýza</title><style>'+css+'</style></head><body>'+''.join(body)+'<script>'+js+'</script></body></html>'
    (OUT/'report.html').write_text(document,encoding='utf-8')
    clean=json.loads(json.dumps(audit,default=lambda x:x.item() if hasattr(x,'item') else str(x)))
    def finite(x):
        if isinstance(x,float) and not np.isfinite(x): return None
        if isinstance(x,dict): return {k:finite(v) for k,v in x.items()}
        if isinstance(x,list): return [finite(v) for v in x]
        return x
    (OUT/'analysis_data.json').write_text(json.dumps(finite(clean),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'report':str(OUT/'report.html'),'rows':len(df),'metric_sections':sum(len(v['metrics']) for v in audit['datasets'].values())},ensure_ascii=False))


if __name__ == '__main__':
    main()
