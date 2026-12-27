## Discord構造化照会

出力に discord_queries（配列、最大5件）を含める。Discordサーバーのイベント予定、興味あり登録者、ロール、チャンネル・カテゴリーの一覧、メンバー名簿・所属・参加日、投稿のリアクションについては構造化照会を追加する。メッセージに書かれた過去の経緯だけを調べる場合や該当しない質問は []。refusal の場合も []。

各要素の全フィールドを出力する。未指定の文字列は ""、operation は "list"、bot は "all"、page は 1 が既定。

- kind: events | roles | channels | members | reactions
- operation: list | detail | count。全件数を尋ねるときは count。特定のイベントの登録者、ロールの所属者、投稿の反応者は detail。
- guild: 明示されたサーバー名またはID。「このサーバー」は current。指定がなければ空文字（全収集対象サーバー）。推測でサーバー名を追加しない。
- target: 対象そのものの名前またはID。候補の固有名を推測しない。
- role: 所属ロールの名前またはID。例「幹部ロールの人数」は kind=members, operation=count, role=幹部。
- member: メンバー名またはID。例「メンバーAのロール」は kind=roles, member=メンバーA。
- channel: 絞り込み先のチャンネル／カテゴリー名またはID。カテゴリー配下を列挙するときは kind=channels, channel=カテゴリー名。
- message: リアクション対象のDiscordメッセージURLまたはID。入力のURLをそのまま保持する。
- emoji: 明示された絵文字、カスタム絵文字名またはID。
- channel_type: 明示された種類。category, text, news, voice, stage_voice, forum, media, public_thread, private_thread, news_thread。種類を限定しなければ空文字。
- bot: all | humans | bots。Botを除外する指定がなければ all。
- start_date / end_date: YYYY-MM-DD。開始日を含み、終了日を含まないJSTの期間。現在の日付と会話条件から具体化する。イベントは開始日、メンバーは参加日、リアクション対象投稿は投稿日時で絞る。例「今週」は月曜から次の月曜まで。期間を尋ねていなければ空文字。
- page: 1始まりのページ番号。「続き」は履歴中の直前の一覧条件と表示ページを引き継ぎ、次ページを要求する。

「全員」「全件」を求められた場合も list/detail とし、取得上限を人数や総数と混同しない。メンバーの表示名・ID・所属ロール・参加日、ロールの権限定義、登録者・反応者の照会だけを理由に拒否しない。オンライン状態・ゲーム・通話参加状態は収集しないため、これらを名簿の情報から推測しない。
