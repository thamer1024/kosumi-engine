# kosumi-engine

[English](README.md)

kosumi-engine は、[KataGo](https://github.com/lightvector/KataGo) v1.19.0 の解析エンジンを Rust に移したものです。`katago analysis` と同じ JSON の要求に答えますが、別のプロセスではなく、呼び出したアプリの中でライブラリとして動きます。1つのアプリが自分の囲碁の AI を持てるようにするためです。名前は囲碁の「コスミ」から取りました。

**これは KataGo ではなく、KataGo の作者が作ったものでも、認めたものでもありません。** kosumi-engine の不具合を KataGo のプロジェクトへ報告しないでください。

## 謝辞

kosumi-engine は KataGo があって初めてできたものです。探索、ニューラルネットの設計、評価のコード、GPU のカーネルは、David J Wu(lightvector)さんと KataGo に貢献した方々の成果です。動かすネットは、KataGo の公開の分散学習([katagotraining.org](https://katagotraining.org/))で作られたもので、計算機を提供した多くの方々のおかげです。皆さまと、KataGo の以前の学習を支えた Jane Street に感謝します。

移植は KataGo の C++ にできるだけ忠実に行いました。移した関数と定数には KataGo の出典を書き、結果は KataGo 本体と数値で比べて確かめています。KataGo と違う所は、そのアプリ(下に書きます)のための選択であり、KataGo より良くしたものではありません。違いと理由は [DIFFERENCES.md](DIFFERENCES.md)(英語)にあります。

強い囲碁のエンジン、最新のエンジンを求める方は、[KataGo](https://github.com/lightvector/KataGo) を使ってください。

## なぜ移したか

kosumi-engine は、1つのアプリを作るために書きました。タブレットからパソコンまで(iPad、Android、Windows、Mac)、いろいろな環境で動く子ども向けの囲碁のアプリです。そこではアプリは、別のエンジンのプロセスを起動してやり取りすることなく、1つのプログラムとして動く必要があります。そのため、解析エンジンを、アプリから直接呼ぶ Rust のライブラリとして書き直しました。

そのため:

- アプリに要る所だけを移しました。探索、人間らしい打ち方のモデル(`humanSLProfile`)、領地など、解析の答えに要るものは残しています。自己対局、学習、貢献、定石のブック、GTP と `analysis` 以外のコマンド、時間の管理、探索のいくつかの付け足しは落としています([DIFFERENCES.md](DIFFERENCES.md))。
- アプリに合うように、KataGo と違う動きにした所があります。たとえば CPU のまとめの大きさや、NVIDIA の GPU での CUDA Graph です([DIFFERENCES.md](DIFFERENCES.md))。

## 本家に追従しない可能性があります

kosumi-engine は、そのアプリのために KataGo v1.19.0 を移したものです。**KataGo の今後の版に追従しない可能性があります。** v1.19.0 より後の KataGo の新しい機能、修正、ネットの形式は、ここに入らないかもしれません。また kosumi-engine は、KataGo ではなくアプリに合わせて変わることがあります。捨てるかもしれない実験でもあります。

## できること

- **Rust のライブラリとして**(`kosumi_engine`): `katago analysis -model -human-model -config -override-config` と同じ引数で `Engine` を始め、`Engine::send` で要求の行を送り、答えの行をコールバックで受け取ります。

  ```rust
  use kosumi_engine::{BackendKind, Engine, EngineArgs};

  let args = EngineArgs {
      model: "kata1-b10c128-s1141046784-d204142634.txt.gz".into(),
      configs: vec!["analysis.cfg".into()],
      backend: BackendKind::Auto,
      ..EngineArgs::default()
  };
  let (engine, info) = Engine::start(&args, |line| println!("{line}"))?;
  engine.send(r#"{"id":"a","moves":[["B","Q16"]],"rules":"japanese","komi":6.5,"boardXSize":19,"boardYSize":19,"analyzeTurns":[1]}"#);
  engine.finish();
  ```

- **プログラムとして**: 標準入出力で `katago analysis` の代わりに置けます。

  ```
  kosumi-engine analysis -model FILE [-human-model FILE] -config FILE [-override-config K=V,...] [-backend NAME]
  ```

- **要求**: 解析の要求(`moves`、`initialStones`、`rules`、`komi`、`analyzeTurns`、`maxVisits`、`allowMoves`、`includeOwnership`、`includePolicy`、`overrideSettings`、`priority` など)、`query_version`、`query_models`、`clear_cache`、`terminate`、`terminate_all`、`benchmark`(kosumi-engine だけのもの)。答えは KataGo と同じ形です。項目は [KataGo の解析エンジンの説明](https://github.com/lightvector/KataGo/blob/v1.19.0/docs/Analysis_Engine.md)を見てください。
- **ネット**: KataGo のモデルのファイルをそのまま読みます。畳み込みのネット(b10c128、b18c384nbt など)、人間のモデル、Transformer のネット(tf3 など)。モデルの版は 8〜17 です。
- **計算の種類**:

  | 計算の種類 | 機能(feature) | 移したもと |
  |---|---|---|
  | CPU | (いつも) | KataGo の Eigen 版 |
  | OpenCL | `opencl` | KataGo の OpenCL 版と調律、そのカーネル |
  | CUDA | `cuda` | KataGo の CUDA 版、そのカーネル |
  | TensorRT | `tensorrt` | KataGo の TensorRT 版 |
  | Metal | `metal` | Metal Fused(KataGo の Metal 版から分かれたもの)と KataGo の MPSGraph の版の、速いほう |
  | wgpu(Vulkan、DirectX 12、Metal) | `wgpu` | kosumi-engine 独自。OpenCL のない装置のため |

  `-backend auto`(プログラムの既定)は、ビルドに入っているもののうち最初に起動できたものを使います。

## 人間らしく打つ相手

決めた棋力の人のように打つ相手は、KataGo の `gtp_human5k_example.cfg` と `gtp_human9d_search_example.cfg` と同じく、2つのネットで作れます。普通のネットを `-model`(`EngineArgs::model`、たとえば b10c128)に、KataGo の人間のモデル `b18c384nbt-humanv0.bin.gz` を `-human-model`(`EngineArgs::human_model`)に渡します。普通のネットが手の良し悪しを見て、人間のモデルが `humanSLProfile` の棋力の人の打ちそうな手を出します(`preaz_20k`〜`preaz_9d`、`rank_20k`〜`rank_9d`、`proyear_1800`〜`proyear_2023`)。

| 段階 | `maxVisits` | 設定 | 打つ手 |
|---|---|---|---|
| 初級 | 1 | `humanSLProfile` | `humanPolicy`(`includePolicy` を付ける)から選ぶ。人間のモデルの次の手の予想 |
| KataGo の `gtp_human5k_example.cfg` | 40 | `humanSLChosenMoveProp = 1.0`、`humanSLChosenMoveIgnorePass = true`、`humanSLChosenMovePiklLambda = 100000000`、`humanSLCpuctExploration = 0.50`、`humanSLCpuctPermanent = 0.2` | 手は人間のモデルの予想のまま。探索は、パスと投了の判断のため |
| KataGo の `gtp_human9d_search_example.cfg`(上限) | 400 | `humanSLProfile = preaz_9d`、`humanSLChosenMoveProp = 1.0`、`humanSLChosenMoveIgnorePass = true`、`humanSLChosenMovePiklLambda = 0.08`、`humanSLRootExploreProbWeightless = 0.8`、`humanSLCpuctExploration = 0.50`、`humanSLCpuctPermanent = 2.0`、探索のスレッド 8 | 人間のモデルの手のうち、普通のネットの判断で大きく損な手の重みを下げる |

- kosumi-engine は解析エンジンなので、手は打ちません。答えの `moveInfos` の各手に、`humanPrior`(人間のモデルがその手を打つ確率)と `playSelectionValue`(KataGo の GTP が手を選ぶ重み。上の設定で決まる)が入ります。KataGo は、この重みを `chosenMoveTemperature` の逆数で累乗して、1つ引きます。その抽選はアプリの側で行います。普通のネットの判断を使うとき(`humanSLChosenMovePiklLambda` が約1より小さいとき)、KataGo は 30〜40 回より少ない探索を勧めていません。
- 2つのネットを両方評価するので、メモリーも2つ分です。iPad と Mac で Neural Engine を使うには、両方のネットの Core ML 向けの網が `coremlModelDir` に要ります(変換のしかたは「ビルド」の節)。探索がこれだけ少ないと、多くのスレッドでの1秒あたりの探索回数はあまり効きません。待ち時間を決めるのは、エンジンの起動と、それぞれのネットの数回の評価です。`benchmark` の `tune: "all"` で測って保存する設定は、数百回の探索を数スレッドで流す解析の負荷で測ったもので、`-model` のネットについて保存されます。

## ビルド

```
cargo build --release
cargo build --release --features "opencl cuda tensorrt wgpu"
```

NVIDIA の計算の種類は、起動のときに NVIDIA のライブラリーを読みます([DIFFERENCES.md](DIFFERENCES.md#nvidia-runtime))。TensorRT のビルドには、その頭のファイルが要ります(`crates/kosumi-engine/build.rs`)。ネットのファイルは含めていないので、[katagotraining.org](https://katagotraining.org/) から落としてください。

Apple の Neural Engine で動かすには、前もってネットを Core ML 向けに変換します。Xcode、cmake、ninja、protobuf、abseil、pkg-config のある Mac で行います(`brew install cmake ninja protobuf abseil pkgconf`)。変換には KataGo v1.19.0 の変換器を使うので、そのソースを `reference/katago-src` に置きます(`git clone --branch v1.19.0 https://github.com/lightvector/KataGo reference/katago-src`)。

```
cargo build --release
tools/coreml-convert/convert.sh -o models/coreml モデルのファイル...
```

モデルごとに `名前.19x19.mlmodelc` と `名前.kosumi-net.json` が `models/coreml` にできます。このフォルダーを、設定の `coremlModelDir` に書きます([DIFFERENCES.md](DIFFERENCES.md#metal))。変換したネットも、このリポジトリには含めていません。変換しても、KataGo のネットのライセンスが当てはまります([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md))。

## 今の状態

実験の段階です。KataGo v1.19.0 と比べて確かめています。1回のネットの評価は `kata-raw-nn` と `kata-raw-human-nn` と、探索の答えはスレッド1つ、ノイズなしの `katago analysis` と比べました([DIFFERENCES.md](DIFFERENCES.md#how-kosumi-engine-is-checked-against-katago))。Linux、Windows、Mac、iPad で動かしました。Android ではまだ試していません。

## ライセンス

MIT です([LICENSE](LICENSE))。kosumi-engine は、MIT ライセンスの KataGo から移したコードと、KataGo が CLBlast から取った OpenCL のカーネル(Apache 2.0)を含みます。それらの著作権とライセンスの全文は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) にあります。ネットには、落とす所に示された別のライセンスがあります。
