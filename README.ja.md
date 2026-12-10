# kosumi-engine

[English](README.md)

kosumi-engine は、[KataGo](https://github.com/lightvector/KataGo) v1.18.1 の解析エンジンを Rust に移したものです。`katago analysis` と同じ JSON の要求に答えますが、別のプロセスではなく、呼び出したアプリの中でライブラリとして動きます。1つのアプリが自分の囲碁の AI を持てるようにするためです。名前は囲碁の「コスミ」から取りました。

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

kosumi-engine は、そのアプリのために KataGo v1.18.1 を移したものです。**KataGo の今後の版に追従しない可能性があります。** v1.18.1 より後の KataGo の新しい機能、修正、ネットの形式は、ここに入らないかもしれません。また kosumi-engine は、KataGo ではなくアプリに合わせて変わることがあります。捨てるかもしれない実験でもあります。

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

- **要求**: 解析の要求(`moves`、`initialStones`、`rules`、`komi`、`analyzeTurns`、`maxVisits`、`allowMoves`、`includeOwnership`、`includePolicy`、`overrideSettings`、`priority` など)、`query_version`、`query_models`、`clear_cache`、`terminate`、`terminate_all`、`benchmark`(kosumi-engine だけのもの)。答えは KataGo と同じ形です。項目は [KataGo の解析エンジンの説明](https://github.com/lightvector/KataGo/blob/v1.18.1/docs/Analysis_Engine.md)を見てください。
- **ネット**: KataGo のモデルのファイルをそのまま読みます。畳み込みのネット(b10c128、b18c384nbt など)、人間のモデル、Transformer のネット(tf3 など)。モデルの版は 8〜17 です。
- **計算の種類**:

  | 計算の種類 | 機能(feature) | 移したもと |
  |---|---|---|
  | CPU | (いつも) | KataGo の Eigen 版 |
  | OpenCL | `opencl` | KataGo の OpenCL 版と調律、そのカーネル |
  | CUDA | `cuda` | KataGo の CUDA 版、そのカーネル |
  | TensorRT | `tensorrt` | KataGo の TensorRT 版 |
  | Metal | `metal` | Metal Fused(KataGo の Metal 版から分かれたもの) |
  | wgpu(Vulkan、DirectX 12、Metal) | `wgpu` | kosumi-engine 独自。OpenCL のない装置のため |

  `-backend auto`(プログラムの既定)は、ビルドに入っているもののうち最初に起動できたものを使います。

## ビルド

```
cargo build --release
cargo build --release --features "opencl cuda tensorrt wgpu"
```

NVIDIA の計算の種類は、起動のときに NVIDIA のライブラリーを読みます([DIFFERENCES.md](DIFFERENCES.md#nvidia-runtime))。TensorRT のビルドには、その頭のファイルが要ります(`crates/kosumi-engine/build.rs`)。ネットのファイルは含めていないので、[katagotraining.org](https://katagotraining.org/) から落としてください。

## 今の状態

実験の段階です。KataGo v1.18.1 と比べて確かめています。1回のネットの評価は `kata-raw-nn` と `kata-raw-human-nn` と、探索の答えはスレッド1つ、ノイズなしの `katago analysis` と比べました([DIFFERENCES.md](DIFFERENCES.md#how-kosumi-engine-is-checked-against-katago))。Linux と Windows で動かしました。Metal 版は CPU の模擬でしか確かめておらず、Mac、iPad、Android ではまだ試していません。

## ライセンス

MIT です([LICENSE](LICENSE))。kosumi-engine は、MIT ライセンスの KataGo から移したコードと、KataGo が CLBlast から取った OpenCL のカーネル(Apache 2.0)を含みます。それらの著作権とライセンスの全文は [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) にあります。ネットには、落とす所に示された別のライセンスがあります。
