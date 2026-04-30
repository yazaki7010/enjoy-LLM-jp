# enjoy-LLM-jp

研究室メンバー向けに作った、`llm-jp/llm-jp-4-8b-base` と `llm-jp/llm-jp-4-8b-thinking` をローカル環境で試すための最小サンプルです。

Hugging Face Transformersを使ってモデルを読み込み、bitsandbytesで4bit量子化して推論します。
16GB VRAM程度のGPUでも試しやすいように、コードはできるだけ短く、各行にコメントを付けています。

## Requirements

- NVIDIA GPU
- NVIDIA Driver / CUDA が利用できる環境
- `uv`
- Hugging Faceからモデルをダウンロードできるネットワーク環境（17GBくらいある）
- Hugging FaceのReadアクセストークン

GPUがPythonから見えているかは、次のコマンドで確認できます。

```bash
uv run python -c 'import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))'
```

`True` とGPU名が表示されればOKです。

## Setup

このリポジトリを取得したあと、プロジェクトフォルダで依存関係をインストールします。

```bash
cd enjoy-LLM-jp
uv sync
```

Hugging Faceから安定してモデルをダウンロードするために、各自のReadアクセストークンでログインします。

```bash
uv run hf auth login
```

アクセストークンは、Hugging Faceの設定画面から作成できます。

https://huggingface.co/settings/tokens

今回の用途では `Read` 権限のトークンで十分です。
トークンはパスワードに近い秘密情報なので、GitHub、README、チャット、ソースコードには書かないでください。

`hf auth login` で保存されるトークンは、このプロジェクト専用ではなくユーザー単位の設定です。
通常は `~/.cache/huggingface/token` に保存され、同じユーザーの別プロジェクトからも使われます。

初回実行時には、Hugging Faceからモデル本体がダウンロードされます。
モデルファイルは大きいので、空き容量と通信環境に注意してください。

## Usage

Baseモデルを試す場合は、次のコマンドで実行します。

```bash
uv run python base.py
```

入力文を変えたい場合は、`base.py` の次の行を書き換えてください。

```python
prompt = "あなたにとって、お昼ご飯とは"
```

例:

```python
prompt = "日本語の大規模言語モデルの特徴は"
```

Thinkingモデルを試す場合は、次のコマンドで実行します。

```bash
uv run python thinking.py
```

入力文を変えたい場合は、`thinking.py` の `messages` 内にある `content` を書き換えてください。

```python
"content": "あなたにとって、お昼ご飯とは？。"
```

Thinkingモデルでは、`reasoning_effort` に `"low"`, `"medium"`, `"high"` を指定できます。

```python
reasoning_effort="medium"
```

`reasoning_effort` は、モデルにどれくらい考えさせるかを指定する設定です。
`"low"` は速めで軽い応答、`"medium"` は標準、`"high"` はより丁寧に考える応答になりやすい設定です。
`"high"` は生成が長くなりやすく、推論時間やVRAM使用量も増えやすいので、まずは `"medium"` から試してください。

`llm-jp-4-8b-base` と `llm-jp-4-8b-thinking` は別モデルなので、Thinkingモデルの初回実行時には別途モデル本体のダウンロードが発生します。

## About Quantization

このサンプルでは、16GB VRAM程度のGPUでも動かしやすいように4bit量子化を使っています。

```python
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)
```

量子化なしで8BモデルをBF16ロードすると、モデル重みだけでもVRAM使用量がかなり大きくなります。
生成時にはKV cacheなどの追加メモリも使うため、16GB VRAMでは4bit量子化で始めるのが無難です。

RTX 4060 TiなどBF16に対応したGPUでは、次のように変更して試すこともできます。

```python
bnb_4bit_compute_dtype=torch.bfloat16,
```

まずは `torch.float16` のまま動作確認し、その後 `torch.bfloat16` を試すのがおすすめです。

## Notes

- このサンプルで使っているのは Base モデルです。
- Base モデルはチャット用に調整されたモデルではなく、入力文の続きを生成する性質が強いです。
- チャットのような応答やthinkingを試したい場合は、`thinking.py` を使ってください。
- 出力が長すぎる場合やVRAM使用量が気になる場合は、`base.py` 内の `max_new_tokens` を小さくしてください。
