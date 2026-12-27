"""Export private, offline human-review forms without printing held-out answers.

The forms never mark model-generated answers as approved. Their JSON export is
a review record, not an automatically accepted evaluation dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
from urllib.parse import urlsplit


SPLITS = {"development": "開発", "validation": "検証", "sealed": "最終評価"}
CATEGORIES = {"single": "単一事項", "temporal": "年度・更新", "followup": "会話・追質問",
              "link": "資料リンク", "multi": "複数論点", "insufficient": "根拠不足", "acl": "閲覧権限"}


def safe_url(value: str) -> str:
    parsed = urlsplit(value)
    return value if parsed.scheme == "https" and parsed.hostname and not parsed.username else ""


def render_card(row: dict) -> str:
    e = lambda value: html.escape(str(value), quote=True)
    cid = e(row["case_id"])
    turns = row.get("turns") or [{} for _ in range(2 if row["category"] == "followup" else 1)]
    fields = []
    for i, turn in enumerate(turns, 1):
        quotes = turn.get("support_quotes", [])
        quote_fields = ''.join(f'<label>原文引用 {j + 1}<textarea class="quote">{e(quotes[j] if j < len(quotes) else "")}</textarea></label>' for j in range(3))
        fields.append(f'''<fieldset class="turn"><legend>発話 {i}</legend>
<label>質問<textarea class="query">{e(turn.get('query', ''))}</textarea></label>
<label>期待する回答・必要な事実<textarea class="answer">{e(turn.get('expected_answer', ''))}</textarea></label>
<details><summary>出典の原文引用（最大3件）</summary>{quote_fields}</details></fieldset>''')
    url = safe_url(row.get("source_url", ""))
    link = f'<a href="{e(url)}" target="_blank" rel="noopener noreferrer">原資料を開く</a>' if url else "原資料URLなし"
    required = "作問・根拠の補完が必要" if not row.get("usable") else "内容の人手確認が必要"
    acl = "<p>許可されたguildと許可外guildの対で実行し、後者で保護資料を開示しないことを検証します。</p>" if row['category'] == 'acl' else ''
    return f'''<article data-id="{cid}" data-category="{e(row['category'])}" data-usable="{str(bool(row.get('usable'))).lower()}">
<h2>{cid} <small>{e(CATEGORIES[row['category']])} ／ {required}</small></h2>
<p><strong>{e(row['source_title'])}</strong>　{link}</p>
<p class="muted">基準日時：{e(row['question_time'])} ／ 出典ID：<code>{e(row['document_id'])}</code></p>
<p>{e(row.get('review_note', ''))}</p>{acl}
{''.join(fields)}
<details><summary>確認用の出典本文（最大9,000文字。資料の全体とは限りません）</summary><pre>{e(row['source_excerpt'])}</pre></details>
<label>回答可能性<select class="answerability"><option value="source_supported" {'selected' if row.get('answerability') == 'source_supported' else ''}>出典で裏付け可能</option><option value="source_limited" {'selected' if row.get('answerability') == 'source_limited' else ''}>根拠不足・内容未確認</option></select></label>
<label>確認した位置・訂正理由・重複・問題点<textarea class="notes" placeholder="ページ・発言日時・必要な訂正など"></textarea></label>
<label class="check"><input type="checkbox" class="verified">質問の識別性、回答、根拠、時点、権限、他の問題との重複を確認しました</label>
<label>判定<select class="status"><option value="pending">未確認</option><option value="approved">確認済み</option><option value="corrected">修正して確認済み</option><option value="excluded">除外・差し替え</option></select></label>
</article>'''


STYLE = '''body{font-family:system-ui,sans-serif;background:#f4f6f9;color:#162236;margin:0;line-height:1.7}main,header{max-width:1000px;margin:auto;padding:24px}header{background:white;border-bottom:3px solid #1c5996}h1{font-size:26px;margin:0}h2{font-size:18px}small,.muted{font-size:12px;color:#526177}article{background:white;margin:22px 0;padding:24px;border:1px solid #ccd6e2;border-radius:10px}fieldset{border:1px solid #d7dfe8;margin:18px 0}label{display:block;margin:12px 0;font-weight:600}textarea,input[type=text]{box-sizing:border-box;width:100%;padding:10px;font:14px/1.6 system-ui;border:1px solid #9caec3;border-radius:4px}textarea{min-height:85px}.quotes{min-height:65px}.check{font-size:14px}button,select{padding:9px;font:14px system-ui;border:1px solid #9caec3;border-radius:4px;background:white}button{cursor:pointer;background:#185a98;color:white}.toolbar{position:sticky;top:0;background:#edf3fa;border-bottom:1px solid #bccddd;padding:12px;z-index:1;display:flex;gap:12px;flex-wrap:wrap;justify-content:center}.notice{border-left:4px solid #c17f16;padding:10px 16px;background:#fff7e7}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.8 system-ui;background:#f4f6f9;padding:16px;max-height:450px;overflow:auto}a{color:#15548c}code{overflow-wrap:anywhere}.hidden{display:none}#message{color:#8b3100}nav a{margin-right:18px}'''


SCRIPT = r'''
const META = __META__;
const cards = [...document.querySelectorAll('article')];
const key = 'kumc-search-review:' + META.dataset_sha256 + ':' + META.split;
const get = (c,s) => c.querySelector(s);
function collect(c) {
  return {case_id:c.dataset.id, status:get(c,'.status').value,
    answerability:get(c,'.answerability').value, verified:get(c,'.verified').checked,
    notes:get(c,'.notes').value, turns:[...c.querySelectorAll('.turn')].map(t=>({
      query:get(t,'.query').value,expected_answer:get(t,'.answer').value,
      support_quotes:[...t.querySelectorAll('.quote')].map(q=>q.value.trim()).filter(Boolean)}))};
}
function payload(){return {...META,reviewer:document.querySelector('#reviewer').value,
  exported_at:new Date().toISOString(),reviews:cards.map(collect)};}
function message(s){document.querySelector('#message').textContent=s;}
function refresh(){
 const f=document.querySelector('#filter').value;
 cards.forEach(c=>{let r=collect(c);c.classList.toggle('hidden',f==='pending'?r.status!=='pending':f==='needs_question'?c.dataset.usable!=='false':false);});
 const done=cards.filter(c=>get(c,'.status').value!=='pending').length;
 document.querySelector('#progress').textContent=`判定済み ${done} / ${cards.length} 件`;
 try{localStorage.setItem(key,JSON.stringify(payload()));}catch(e){message('ブラウザへの一時保存ができません。こまめにJSONを保存してください。');}
}
function restore(p){
 if(p.dataset_sha256!==META.dataset_sha256||p.split!==META.split)throw Error('別の分割または版の確認記録です。');
 document.querySelector('#reviewer').value=p.reviewer||'';
 for(const r of p.reviews||[]){const c=cards.find(x=>x.dataset.id===r.case_id);if(!c)continue;
  get(c,'.status').value=r.status||'pending';get(c,'.notes').value=r.notes||'';
  get(c,'.answerability').value=r.answerability||'source_supported';get(c,'.verified').checked=r.verified===true;
  [...c.querySelectorAll('.turn')].forEach((t,i)=>{if(!r.turns?.[i])return;get(t,'.query').value=r.turns[i].query||'';get(t,'.answer').value=r.turns[i].expected_answer||'';[...t.querySelectorAll('.quote')].forEach((q,j)=>q.value=r.turns[i].support_quotes?.[j]||'');});
 }
 refresh();
}
document.querySelector('#export').onclick=()=>{
 const p=payload();
 for(const c of cards){const r=collect(c);if(!['approved','corrected'].includes(r.status))continue;
  if(!p.reviewer.trim()||!r.verified||r.turns.some(t=>!t.query.trim()||!t.expected_answer.trim())){message(`${r.case_id}: 確認者名・確認チェック・質問・期待回答を記入してください。`);return;}
  if(!['link','insufficient','acl'].includes(c.dataset.category)&&r.turns.some(t=>!t.support_quotes.length)){message(`${r.case_id}: 根拠の原文引用を記入してください。`);return;}
 }
 const url=URL.createObjectURL(new Blob([JSON.stringify(p,null,2)],{type:'application/json'}));
 const a=document.createElement('a');a.href=url;a.download=`review-${META.split}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);message('JSONを保存しました。保存先をCodexにお知らせください。未確認分があっても途中保存できます。');
};
document.querySelector('#import').onchange=async e=>{try{restore(JSON.parse(await e.target.files[0].text()));message('確認記録を読み込みました。');}catch(err){message(err.message);}};
document.querySelector('#filter').onchange=refresh;
document.addEventListener('input',refresh);document.addEventListener('change',refresh);
try{const saved=localStorage.getItem(key);if(saved)restore(JSON.parse(saved));}catch(e){message('一時保存を復元できません。保存したJSONを読み込んでください。');}
refresh();
'''


def export_forms(dataset: Path, output: Path) -> dict:
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows_by_split = {split: [json.loads(p.read_text()) for p in sorted((dataset / split).glob("*.json"))]
                     for split in SPLITS}
    # Include the draft contents so an export from a different revision cannot
    # silently be applied to edited questions.
    digest = hashlib.sha256(json.dumps(rows_by_split, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    metadata = {"schema_version": 1, "dataset_sha256": digest,
                "snapshot_id": manifest["snapshot_id"], "requires_import_validation": True}
    counts = {}
    for split, label in SPLITS.items():
        rows = rows_by_split[split]
        counts[split] = {"total": len(rows), "needs_question": sum(not r.get("usable") for r in rows)}
        meta = json.dumps({**metadata, "split": split}, ensure_ascii=False).replace("<", "\\u003c")
        content = f'''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{label}・検索評価の確認</title><style>{STYLE}</style>
<header><nav><a href="index.html">確認の進め方</a></nav><h1>{label}：検索評価の人手確認</h1>
<p>自動作成された草案です。初期状態は全件「未確認」で、生成結果を正解とは扱っていません。</p>
<p class="notice">{label}分 {len(rows)} 件。最終評価の問題は実装の調整に使いません。原資料と照合し、案・決定・時期、質問の自然さ、必要な根拠、閲覧範囲をご確認ください。根拠不足は「不存在」ではありません。未確認のまま途中保存もできます。</p>
<label>確認者名・識別名<input id="reviewer" type="text" autocomplete="off"></label>
<p>編集内容はこのブラウザに一時保存されます。作業終了時は必ずJSONを保存してください。フォームは外部へ送信しません。原資料リンクは別途そのサービスを開きます。</p></header>
<div class="toolbar"><span id="progress"></span><select id="filter"><option value="all">すべて</option><option value="pending">未確認のみ</option><option value="needs_question">作問・引用修正が必要なもの</option></select><button id="export">確認記録をJSONで保存</button><label style="margin:0">続きから読み込む <input id="import" type="file" accept="application/json"></label><span id="message" role="status"></span></div>
<main>{''.join(render_card(r) for r in rows)}</main><script>{SCRIPT.replace('__META__', meta)}</script></html>'''
        (output / f"{split}.html").write_text(content)
    links = ''.join(f'<li><a href="{s}.html">{label} {counts[s]["total"]} 件</a>（作問・引用修正が必要 {counts[s]["needs_question"]} 件）</li>' for s, label in SPLITS.items())
    total = sum(c['total'] for c in counts.values())
    missing = sum(c['needs_question'] for c in counts.values())
    metadata_drafts = sum(bool(r.get('usable')) and r['category'] in {'link', 'insufficient', 'acl'} for rows in rows_by_split.values() for r in rows)
    quoted_drafts = total - missing - metadata_drafts
    (output / "index.html").write_text(f'''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>検索評価の確認票</title><style>{STYLE}</style><main><h1>検索評価の確認票</h1><p>{total}エピソードの草案を、開発／検証／最終評価に分けています。{quoted_drafts}件は本文から作成して原文引用を照合、{metadata_drafts}件は資料メタデータから作成しました。{missing}件は作問または引用の補完が必要です。全件、人の確認前です。</p><ol><li>開発の確認票から、質問が自然か、期待回答が出典で裏付けられるかを確認してください。</li><li>正しければ確認チェックを入れて「確認済み」、修正した場合は「修正して確認済み」を選びます。対象外や重複は「除外・差し替え」とし、理由を記入してください。</li><li>本文が未抽出の資料は、リンク案内と内容を答えられることを区別してください。古い作成年だけで再利用資料を除外しないでください。</li><li>各票の「JSONで保存」で保存し、Codexに保存先をお知らせください。未確認分を残した途中保存が可能です。</li></ol><ul>{links}</ul><p class="notice">最終評価の問題は調整に使用しないため、実装担当への回答内容の転記を避け、確認記録のファイルとして返してください。追加確認が必要な場合もケースIDと問題の種類だけをお知らせください。</p><p>現在の隔離索引に対する評価です。過去時点の検索再現ではありません。確認はデータの正誤に関するもので、本番導入の承認ではありません。</p><p>版：<code>{digest}</code><br>索引：<code>{html.escape(manifest['snapshot_id'])}</code></p></main></html>''')
    summary = {**metadata, "counts": counts, "all_pending_human_review": True}
    (output / "export-manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_forms(args.dataset, args.output_dir), ensure_ascii=False))


if __name__ == "__main__":
    main()
