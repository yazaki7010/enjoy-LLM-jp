import torch  # PyTorch本体。テンソル計算やGPU利用、推論モードの指定
from transformers import (  # Hugging Face Transformersから必要な部品読み込み
    AutoModelForCausalLM,  # 文章の続きを生成するCausal Language Modelを自動で読み込むクラス
    AutoTokenizer,  # テキストをモデル用のトークンIDに変換するtokenizerを自動で読み込むクラス
    BitsAndBytesConfig,  # bitsandbytesによる量子化設定を書くためのクラス
)


model_name = "llm-jp/llm-jp-4-8b-base"  # Hugging Face上のモデルID


tokenizer = AutoTokenizer.from_pretrained(  # モデルに対応したtokenizerをHugging Faceから読み込み
    model_name,  # どのモデルのtokenizerを読むかを指定
    trust_remote_code=True,  # モデル側が独自コードを使う場合に、それを許可
)


quantization_config = BitsAndBytesConfig(  # 16GB VRAMでも読みやすいように4bit量子化の設定
    load_in_4bit=True,  # モデルの重みを4bitで読み込み
    bnb_4bit_quant_type="nf4",  # LLMでよく使われるNF4という4bit量子化方式
    bnb_4bit_use_double_quant=True,  # 量子化情報もさらに圧縮してVRAM使用量を少し減らしたい
    bnb_4bit_compute_dtype=torch.float16,  # 4bit重みを使った計算時はfloat16で計算
)


model = AutoModelForCausalLM.from_pretrained(  # 文章生成モデル本体をHugging Faceから読み込み
    model_name,  # どのモデルを読むかを指定
    device_map="auto",  # GPU/CPUのどこにモデルを置くかを自動で決めるところ
    quantization_config=quantization_config,  # 上で作った4bit量子化設定を使う
    trust_remote_code=True,  # モデル側が独自コードを使う場合に、それを許可（LLM-jpはこれ必須）
)


prompt = "あなたにとって、お昼ご飯とは？"  # 入力文


inputs = tokenizer(  # 入力文をモデルが扱えるトークンIDに変換
    prompt,  # 変換したい文章
    return_tensors="pt",  # PyTorch形式のテンソルとして返す
).to(model.device)  # 入力テンソルをモデルと同じGPU/CPU上に移動


with torch.inference_mode():  # 推論専用モードにして、勾配計算を止めてメモリ使用量を減らす
    outputs = model.generate(  # モデルに文章の続きを生成
        **inputs,  # tokenizerが作った入力テンソルをgenerateに渡す
        max_new_tokens=200,  # 最大で新しく200トークン生成
        do_sample=True,  # 毎回少し違う出力になるように確率的に生成
        temperature=0.7,  # 値が高いほどランダム、低いほど無難な出力になりやすい
        top_p=0.95,  # 確率上位95%ぶんの候補から次トークンを選び
        repetition_penalty=1.05,  # 同じ表現の繰り返しを少し抑え
        pad_token_id=tokenizer.eos_token_id,  # paddingが必要な場合はEOSトークンを使う
    )


generated_text = tokenizer.decode(  # 生成されたトークンID列を普通の文字列に戻
    outputs[0],  # バッチの最初の生成結果を取り出す
    skip_special_tokens=True,  # EOSなどの特殊トークンは表示しないように
)


print(generated_text)  # 生成された文章を画面に表示
