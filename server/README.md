# KUMC-Agent サーバー版

このディレクトリは稼働版から取り出したソースです。リポジトリ直下の実装とは分けて管理します。以下の相対パスとコマンドの起点は `server/` です。

## 利用前の確認

- 運用中の設定、認証情報、収集データ、モデル、ログ、個別のテスト資料は含みません。例示中の人物名は一般化しています。
- `configs/ops/*.yaml.example` はソース上の設定項目を整理した記入用の雛形です。値は空で、全設定を網羅していません。実行には同じ場所に6個の検証済みYAMLファイルを別途用意してください。環境変数名は `.env.example` にまとめました。
- Compose定義やOpenClawの運用設定、団体固有のプロンプトは別途必要です。以下の既存手順には、非公開の環境や追加ファイルが必要な箇所があります。運用環境への反映、外部APIとの接続やBotの起動は行いません。
- ルート版とテスト名が重複します。テスト実行時は作業ディレクトリとPythonプロセスを分けてください。

KUMC-Agent は `Discord Bot` / `CLI` / 将来の `HTTP API` を前提に再設計された Python プロジェクトです。
現在は **RAG / Index / Eval** を本移行済み、`HTTP` は stub 実装です。

## 1. Architecture

実装正本は `src/kumc_agent` のみです。`app/src` 互換は提供しません。

- `frontends`
  - Discord / Console / HTTP の入出力層
  - usecase 呼び出しのみを担当
- `usecases`
  - workflow / orchestration 層
  - Chat, Index build/update, Ragas eval など
- `domain`
  - 不変モデル、ports(protocol)、policies
  - 外部 SDK 依存なし
- `features`
  - 機能単位サービス層（`rag`, `indexing`）
- `infra`
  - 外部依存実装（Google API, Discord, FAISS/BM25, Gemini/llama.cpp, storage 等）
- `runtime`
  - DI と起動時 wiring (`container.py`, `context.py`)
- `config`
  - 設定読み込み・マージ・ENV マッピング

## 2. Directory Layout

```text
KUMC-Agent/
  configs/
    ops/
  assets/
    prompts/
    templates/
  data/
    raw/
    processed/
    chunks/
      first_rec_chunk/
      second_rec_chunk/
      sparse_second_rec_chunk/
      summery_chunk/
    index/
    cache/
    eval/
  model/
    llm/
    embedding/
    cross-encoder/
    ocr/
  src/kumc_agent/
  tests/
```

## 3. Config System

設定は `configs/ops/*.yaml` で管理します。

優先順位は固定です。

1. `ops defaults`
2. `environment variables`

マージ仕様:

- deep-merge
- scalar: 後勝ち
- list: 完全置換
- 未知キー: 起動エラー

### Discordサーバー情報

`integrations.discord.server_state_enabled: true` の場合、既存の定期・手動更新で
イベント（興味あり登録者を含む）、ロール、チャンネル・カテゴリー、メンバー、
メッセージのリアクションを収集します。`state_page_size` は一覧の表示件数です（既定50件）。
情報は収集時点の状態で置き換え、変更履歴やオンライン・ゲーム・通話参加状態は保持しません。
Bot・Webhook・添付だけの投稿、ボイス・ステージ内のチャットもリアクションの対象です。

導入手順:

1. [Discord Developer Portal](https://discord.com/developers/applications) の対象Botで
   **Bot → Privileged Gateway Intents → Server Members Intent** を有効化してください。
   既存のMessage Content Intent、収集対象チャンネルの閲覧・履歴閲覧権限も必要です。
   メンバーはRESTで取得するため、メンバーIntent不足でBotのGateway接続全体を止めません。
2. `requirements.txt` の依存関係を更新してください。通常・スーパーリアクションの
   区別には `discord.py>=2.4,<3` が必要です。
3. `PYTHONPATH=src python -m kumc_agent.cli index update` で初回収集・公開してください。
   旧インデックスを利用中の追加情報は「未収集」となります。
4. 「今週のDiscordイベント」「幹部ロールの人数と全員」「カテゴリー別のチャンネル一覧」
   「この投稿に誰が反応したか（投稿URL）」を質問し、日時・人数・出典・一覧の続きを確認してください。

通常・fast・heavy・CLI・OpenClawはいずれも共通の構造化照会を利用します。
構造化照会にはroutingを有効にしてください。fastでも照会条件のルーティングを実行します。
収集対象と質問受付のサーバー設定は従来どおり独立しており、質問許可サーバーから
収集対象サーバーを横断できます。質問者個別のチャンネル権限による再制限は行いません。

追加情報はDiscordソース世代の `state` 領域に保存し、検索文書とSQLite台帳を
インデックスの同一世代へ公開します。台帳の件数・所属関係は全文を対象に計算し、
表示ページや通常検索のtop-kを総数に使いません。取得時刻だけの変更は再埋め込みしません。
取得失敗・途中取得・権限喪失・更新未公開は正常な0件と区別します。公開失敗や
古い世代へのrollback時も、現行ソースと一致しない情報は回答から除外されます。

イベント登録者は「興味あり」を表し、実参加者の記録ではありません。
通常・スーパーリアクションの件数と、重複を除いた人数は別々に扱います。
定期収集の間に作成・終了したイベントや、一時的に付いて解除された反応を
網羅することはできません。多数の反応者がいる場合、更新時間はページ取得分だけ増加します。

### Auto index scheduler

Discord frontend が通常 mode / OpenClaw mode の両方で scheduler authority を持ちます。
OpenClaw は回答生成用の CLI backend であり、OpenClaw 側で KUMC の index cron を
別途登録しないでください。

`configs/ops/scheduler.yaml` では次を設定します。

- `auto_index_enabled`: 自動更新の有効・無効
- `auto_index_time`: JST の基準時刻 (`HH:MM`)
- `auto_index_weekdays`: 実行曜日 (`0` が月曜、`6` が日曜、空なら毎日)
- `auto_index_catch_up_window_minutes`: 基準時刻を過ぎた後に追いつき実行する期間
- `auto_index_retry_initial_delay_seconds`: busy / lock / build failure 後の初回再試行間隔
- `auto_index_retry_max_delay_seconds`: 再試行間隔の上限
- `auto_index_retry_backoff_multiplier`: 再試行間隔の倍率

実行状態は `data/ops/auto_index_scheduler.json` に atomic 保存します。scheduled slot
ごとの idempotency key、attempt count、`last_attempt_at`、`last_success_at`、
`next_retry_at` を保持するため、再起動後も同じ slot を重複実行しません。state claim は
file lock、実際の index build は heartbeat 付き index lease で多重実行を防ぎます。

## 4. Environment Variables

`.env` と `.env.example` は新キー体系に統一しています。

最小必須:

- `KUMC_DISCORD_BOT_TOKEN`
- `KUMC_OPENCLAW_ENABLED` (`1` で OpenClaw 優先経路を有効化)
- `KUMC_OPENCLAW_AGENT` (OpenClaw の対象 agent ID/名前。既定: `main`)
- `KUMC_OPENCLAW_MODEL` (OpenClaw で使うモデル ID。例: `openai/gpt-6.1-sol`)
- `KUMC_OPENAI_API_KEY` (OpenClaw または RAG が OpenAI モデルを使う場合)
- `OLLAMA_API_KEY` (OpenClaw がローカル Ollama provider を使う場合。通常は `ollama-local`)
- `KUMC_GEMINI_API_KEY`
- `KUMC_GEMINI_REQUESTS_PER_MINUTE` (Gemini API の1分あたり呼び出し上限)
- `KUMC_GOOGLE_APPLICATION_CREDENTIALS`
- `KUMC_DRIVE_FOLDER_ID`
- `KUMC_LOG_LEVEL`

Discord Guild の範囲は、収集・検索対象と質問受付を独立して設定します。どちらも
空の場合は fail-closed です。

- `KUMC_DISCORD_SOURCE_GUILD_ALLOW_LIST`: 収集・検索対象の Guild ID（カンマ区切り）
- `KUMC_DISCORD_QUESTION_GUILD_ALLOW_LIST`: 質問を許可する Guild ID（カンマ区切り）

質問許可 Guild からは、source allowlist 内の全 Guild の資料を横断検索できます。
maintenance 管理者は質問場所の制限を override できますが、source allowlist 外の
資料は検索できません。

RAG の回答生成とルーティングは OpenAI Responses API を使用します。通常RAGは
`gpt-6.1-sol` / `low`、routing・no_rag・refusalは `gpt-6-luna` / `none` です。
モデル関連の設定は `configs/ops/app.yaml` で管理します。

- `rag.routing.provider` / `rag.routing.openai_model`
- `rag.routing.reasoning_effort` (既定: `none`)
- `rag.generation.rag`, `no_rag`, `refusal` の `provider` / `openai_model`
- 各生成プロファイルの `thinking_level` (通常RAG: `low`、no_rag・refusal: `none`)
- `rag.routing.max_new_tokens` (既定: `2048`、推論を含む出力上限)
- `integrations.openclaw.reasoning_effort` (通常: `low`)
- `integrations.openclaw.rag_direct_answer_enabled` (既定: `false`、RAG後の追加検索・統合を許可)

OpenAIの回答生成はStructured Outputsを使い、`answer` と文字列配列の `sources` を返します。
`"2-3"` はコンテキスト2内の発言3を表します。推論トークン消費と出力打ち切りはログへ記録します。

heavy mode は `configs/ops/app.yaml` の `heavy` で管理します。既定では OpenClaw と
RAG 最終回答生成に GPT-6.1 Sol / high を使用し、Discord の一般ユーザーは JST の暦日ごとに
3 回まで利用できます。`security.maintenance_command_author_ids` に含まれるユーザーと
trusted local の CLI / REPL は回数制限の対象外です。利用件数は
`data/ops/heavy_usage.sqlite3` に保存されます。

- `heavy.command_prefix`: Discord専用チャンネルとREPLで使うprefix（既定: `/heavy`）
- `heavy.daily_limit`: Discordユーザーごとの日次上限（同梱設定: `3`）
- `heavy.openclaw_model` / `openclaw_reasoning_effort`: heavy時のOpenClawモデルと推論設定
- `heavy.rag.openai_model` / `reasoning_effort`: heavy時のRAG最終回答モデル

埋め込みと索引作成用モデルは引き続き Gemini を使用します。

## 5. Prompt Management

Prompt の正本は `assets/prompts/*.md` です。
`PROMPT_*` 環境変数は廃止済みです。

## 6. Entrypoints

`src` パッケージを読むため、以下のいずれかを使ってください。

- `pip install -e .`
- `PYTHONPATH=src` を付与

### Discord Bot

```bash
PYTHONPATH=src python -m kumc_agent.frontends.discord.app
```

維持しているコマンド:

- `/ai <query>`
- `/ai heavy <query>`（通常チャンネル）
- `@Bot heavy <query>`（通常チャンネル）
- `/heavy <query>`（`rag.history.special_channel_names` の専用チャンネル）
- `/ai build-index`
- `/ai eval`
- `/ai stop`

`heavy.command_prefix` を `/deep` に変更すると、通常チャンネルの修飾語も `deep`、
専用チャンネルとREPLのprefixも `/deep` になります。

### CLI

```bash
PYTHONPATH=src python -m kumc_agent.cli repl
PYTHONPATH=src python -m kumc_agent.cli chat --query "KUMCの活動内容は？"
PYTHONPATH=src python -m kumc_agent.cli chat --heavy --query "KUMCの活動内容は？"
PYTHONPATH=src python -m kumc_agent.cli tool rag --query "KUMCの活動内容は？"
PYTHONPATH=src python -m kumc_agent.cli index build
PYTHONPATH=src python -m kumc_agent.cli index update
PYTHONPATH=src python -m kumc_agent.cli index rollback
PYTHONPATH=src python -m kumc_agent.cli eval ragas --eval-file data/eval/ragas.jsonl --ragas-batch-size 10
PYTHONPATH=src python -m kumc_agent.cli eval ragas --eval-file data/eval/ragas.jsonl --ragas-batch-size 200 --ragas-max-workers 4 --answer-cache-path data/eval/cache/ragas_answers.jsonl
```

#### `index build` / `index update` の使い分け

- 通常の同期には `index update` を使います。source と index 設定の fingerprint を現行
  release と比較し、変更がなければ現行 snapshot を再利用して
  `status=skipped` / `published=false` を返します。変更がある場合も、embedding 入力が同じ
  chunk（ACL だけ、または embedding 入力に影響しない metadata だけが変わった chunk を含む）
  の vector は cache から再利用します。
- `index build` は no-change skip を行わない明示的な build です。部分 stage を指定する場合は
  `index build --stage <stage>`、cache を使わず全 chunk を再 embedding する場合は
  `index build --full-rebuild` を使います。`--full-rebuild` と `--stage` は併用できません。
  `--full-rebuild` 自体は既存 raw source を削除せず、derived artifact と embedding を
  作り直します。raw reset は `indexing.refresh.clear_raw_data` の明示設定だけで行い、その場合も
  X の権威入力である `tweets*.js` archive は保持します。
- `index update` は差分更新専用です。`index update --full-rebuild` と
  `index update --stage` はエラーになり、それぞれ対応する `index build` command を案内します。
- 部分 stage build は、有効な現行 snapshot/source manifest があり、source 本文・ACL・追加・削除と
  index 設定が変わっていない場合に限り実行できます。未知または設定上無効な stage は拒否します。
  source/config 差分がある場合は通常の `index update` または stage 指定なしの `index build` を
  実行してください。上流 stage を指定した場合は、complete snapshot の整合性を保つため、設定上
  有効な下流 stage も自動的に再生成します。

embedding cache は `configs/ops/app.yaml` の `indexing.embedding_cache.enabled` で有効化し、
`compact_after_publish` で正常 publish 後の不要 record/file の整理を制御します。cache は
`app.cache_dir/index_embeddings`（既定では `data/cache/index_embeddings`）に保存されます。
source tombstone の保持日数は `indexing.incremental.tombstone_retention_days` で設定します。

各 release には source/config fingerprint と差分判定用の
`source_manifest.json`、chunk ごとの embedding identity を記録する
`index/dense_embedding_manifest.jsonl`、全 artifact の checksum と build 結果を持つ
`manifest.json` が出力されます。publish 前には source/document/chunk/vector の対応関係と
keyword index の完全な schema も検証します。no-change skip では新しい release/manifest は
作成しません。

#### Index generation の publish / rollback

`index build`、`index update`、Discord の手動・定期 build は、共通の
process 間 lease を取得してから `data/index/staging/<generation-id>` に
documents、chunks、dense/BM25/keyword index、catalog を作成します。全 artifact の
checksum と件数・対応関係、dense/sparse smoke retrieval が成功した場合だけ
`data/index/releases/<generation-id>` へ移動し、`data/index/current.json` を原子的に
切り替えます。RAG の各回答は開始時の generation を最後まで固定して参照します。

直前 generation へ戻す場合は `index rollback` を実行してください。初回 publish 前の
旧 live 配置に必要 artifact が揃っている場合は、その配置も rollback 先として保持します。
lease と保持世代数は `configs/ops/app.yaml` の `indexing.publish` で調整できます。

#### Discord source lifecycle

Discord source refresh は、各 channel/thread の全履歴を毎回照合し、message ID ごとの
checksum と revision から追加・編集・削除を判定します。raw data は
`data/raw/messages/.staging/<sync-id>` へ作成し、全対象の確認が完了した場合だけ
`data/raw/messages/.releases/<sync-id>` と `data/raw/messages/current.json` へ原子的に
切り替えます。

channel/thread は `active`、`deleted`、`permission_lost`、`quarantined` の状態を持ちます。
編集・削除・ACL 変更を検知した source と、API 応答を完全に確認できなかった source は
query-time filter で即時 fail-closed になります。変更後の source は、first/second/sparse/
summary の有効な全依存 stage と新しい index generation の publish が成功した後だけ
`active` に戻ります。旧 index へ rollback した場合も channel revision が一致しない chunk
は許可されません。`--stage` で依存 stage の一部だけを実行した build では、保留状態を
解除しません。

削除伝播 SLA は「次回の Discord source refresh で検知後、検索からは即時除外し、raw と
派生 chunk/index からは同じ build の正常 publish 完了時までに除去」です。監査用 tombstone
は本文を含めず、`integrations.discord.tombstone_retention_days`（既定 90 日）だけ保持します。
旧配置からの初回移行では、source refresh を有効にした完全 build を実行してください。
初回 lifecycle publish が完了するまでは、既存 Discord index は fail-closed です。

### HTTP (stub)

```bash
PYTHONPATH=src python -m kumc_agent.cli http
# または
PYTHONPATH=src python -m kumc_agent.frontends.http.app
```

## 7. Data / Model Re-allocation

旧配置の内容は新配置へ再配置済みです。

- `app/model/*` -> `model/*`
- `app/data/raw/*` -> `data/raw/*`
- `app/data/index/*` -> `data/index/*`
- `app/data/eval/*` -> `data/eval/*`
- `app/data/first_rec_chunk/*` -> `data/chunks/first_rec_chunk/*`
- `app/data/second_rec_chunk/*` -> `data/chunks/second_rec_chunk/*`
- `app/data/sparse_second_rec_chunk/*` -> `data/chunks/sparse_second_rec_chunk/*`
- `app/data/summery_chunk/*` -> `data/chunks/summery_chunk/*`

既存データの場所を起動時に変更しません。要約チャンクは同じ階層の `summary_chunk` を優先し、旧形式の `summery_chunk` だけがある場合はその場所を引き続き使用します。新規スナップショットでは `summary_chunk` を使用します。両方がある場合の結合や削除は行いません。シンボリックリンクや通常ファイルが選択先にある場合は停止します。

## 8. Tests

プロジェクト直下の pytest は別系統の `server/` を収集から除外します。両方を試す場合は、ルートで `python -m pytest`、別のプロセスで `server/` に移動して `python -m pytest` を実行してください。片方が失敗しても、もう一方の結果は別に記録します。

`tests/fixtures/ops/` の6個のYAMLと `tests/fixtures/openclaw/` の契約例は、検証用の架空の設定です。運用設定として使わないでください。`python -m pytest tests/integration/test_startup_safety.py` で、実際のBotを起動せずに設定の不足、起動時の競合、模擬ログイン失敗とデータの保持を確認できます。運用設定の確認は別で行います。

検索から評価までの統合試験では、評価指標を1つ有効にし、外部評価器を代替して呼び出しと結果の受け渡しを検証します。実モデルの回答品質は測定しません。評価対象がある場合は、指標を1つ以上有効にしてください。全て無効な場合は、回答を生成する前に設定エラーを返します。

```bash
PYTHONPATH=src python -m unittest discover tests
```

実物OpenClaw・native plugin・Unix socket worker・localhost fake modelを通すE2Eは、Node 24.15.0を指定して実行できます（実API key・外部model endpointは不要です）。

```bash
OPENCLAW_E2E_NODE=/path/to/node-24.15.0/bin/node \
  PYTHONPATH=src python -m unittest -v tests.integration.test_openclaw_worker_e2e
```

依存ライブラリが未導入の場合は、まず以下を実行してください。

```bash
pip install -r requirements.txt
```

## 9. Operational Caution

- `.env` の実値（token/api key）はコミットしない
- `data/` と `model/` は大容量のため Git 管理対象外を前提

## 10. OpenClaw Migration Notes

- OpenClaw 連携は `openclaw` CLI を叩く薄いラッパー実装です (`src/kumc_agent/infra/openclaw`)。
- OpenClaw の専用設定・workspaceは `configs/openclaw/` を直接使用します。`OPENCLAW_CONFIG_PATH` / `OPENCLAW_WORKSPACE_DIR` は呼び出しごとにこの管理対象へ固定され、ユーザー所有の `.openclaw/openclaw.json` やworkspaceへ同期・上書きしません。
- OpenClaw の可変stateは `data/openclaw-state/` に分離します。OpenClaw 呼び出しにはスコープごとの安定した `--session-key` を使用し、設定・Skill更新後も会話履歴を分断しません。
- OpenClaw turnは常にembedded local runtime (`openclaw agent --local`) で実行し、Gatewayへの接続試行・自動retryは行いません。OpenAI providerの `agentRuntime` も `openclaw` に固定し、外部harnessへworker capabilityを継承させません。
- `integrations.openclaw.model` は各 `agent` ターンの `--model` として渡し、OpenClaw のグローバルな既定モデルは書き換えません。
- `chat` / `repl` は OpenClaw 優先で実行し、OpenClaw 側が失敗した場合のみ現行 RAG 経路へ自動フォールバックします。フォールバック時も同じスコープの会話履歴を引き継ぎます。
- heavy turnだけ `heavy.openclaw_model` をターン単位で指定し、通常turnのモデルと同じsession履歴を維持します。heavyの通知文はbroker側で表示時に付与し、OpenClaw/RAGのpromptや会話履歴には保存しません。
- OpenClaw から現行 RAG を呼ぶ場合は、native tool plugin `kumc_rag_query` がUnix socket経由でbroker内workerへ接続します。汎用 `exec` / `process` / ファイル編集ツールは専用設定で拒否します。
- worker capabilityを発行できない場合はOpenClawを呼ばず、同じACL・履歴を使ってbroker内RAGへ退避します。ACL、署名鍵、socket、opaque capabilityはモデル入力へ含めません。
- workerの初期上限は同時RAG `1`、待機 `4`、queue待ち `0.25s`、socket handler `8`、停止猶予 `10s` です。`integrations.openclaw.rag_worker_*` で管理し、超過は `worker_overloaded`、停止中は `worker_stopping` としてfail closedします。
- worker/OpenClaw subprocessの前後でcgroup v2/v1（利用不可時は `/proc/self/status`）のcurrent/peak・OOM event差分を記録します。実測前の任意hard memory capは設定していません。
- OpenClaw の期限と明示履歴の上限は `integrations.openclaw.timeout_seconds` / `history_*` で調整できます。
- OpenClaw モード (`KUMC_OPENCLAW_ENABLED=1`) でも Discord ingress、maintenance command、自動 index scheduler は KUMC frontend が所有します。質問回答だけを OpenClaw 優先経路で処理します。
- `.openclaw/openclaw.json` または OpenClaw state に有効な Discord adapter / KUMC index cron がある場合、二重応答・二重 build を避けるため KUMC frontend は起動を拒否します。

## 11. Docker で OpenClaw を利用する

BuildKit を使用し、ビルドコンテキストを `server/` に限定します。専用ステージがロック済みのTypeScript依存を使ってプラグインを生成します。検証時だけ合成ポリシーを読み取り専用でマウントします。運用YAML、OpenClaw設定、団体固有のプロンプト、認証情報、データと実際のCompose定義はビルド入力から分離し、実行環境で別途用意してください。イメージや依存、モデルの新規取得には外部接続が必要です。以下の既存の起動手順は、非公開の設定と復旧手順を確認した環境を前提にしています。

- `docker-compose.yml` のプロジェクトbind mountを通じて、管理対象config/workspace (`configs/openclaw/`) と専用state (`data/openclaw-state/`) を引き継ぎます。`.openclaw/` は参照・変更しません。
- `app/.venv` は匿名 volume (`/app/app/.venv`) でマスクしているため、巨大な `.venv` は引き継ぎません。
- native plugin全体は匿名 volume (`/app/openclaw-plugins/kumc-rag`) でimage側を保持し、プロジェクトbind mountによる所有者変更でOpenClawのplugin安全検査に拒否されないようにします。pluginまたは依存versionを更新した場合は `docker compose up -d --build --force-recreate --renew-anon-volumes bot` でimageとvolumeを同時に再作成します。
- `.secrets/`、`data/`、`model/` はDocker build contextから除外し、実行時のbind mountから参照します。
- コンテナ内では公式 Node.js `24.15.0` のランタイムをdigest固定で使用し、`docker/DockerFile` で OpenClaw `2026.7.1-2` を固定インストールしています。`openclaw` CLI は `.venv` 非依存で実行されます。

```bash
docker compose build --no-cache bot
docker compose up -d --force-recreate --renew-anon-volumes bot
```
