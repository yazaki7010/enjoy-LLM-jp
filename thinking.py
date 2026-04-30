import torch  # PyTorch本体
from transformers import (  # Hugging Face Transformersから必要な部品を読み込み
    AutoModelForCausalLM,  # 文章を生成するCausal Language Modelを自動で読み込むクラス
    AutoTokenizer,  # テキストとトークンIDを相互変換するtokenizerを自動で読み込むクラス
    BitsAndBytesConfig,  # bitsandbytesによる量子化設定を書くためのクラス
)


model_name = "llm-jp/llm-jp-4-8b-thinking"  # Thinking用のLLM-jpモデルID


tokenizer = AutoTokenizer.from_pretrained(  # Thinkingモデルに対応したtokenizerを読み込み
    model_name,  # どのモデルのtokenizerを読むかを指定
    trust_remote_code=True,  # LLM-jp独自のtokenizerとreasoning parserを使うために必要
)


quantization_config = BitsAndBytesConfig(  # 16GB VRAMでも読みやすいように4bit量子化の設定
    load_in_4bit=True,  # モデルの重みを4bitで読み込み
    bnb_4bit_quant_type="nf4",  # LLMでよく使われるNF4という4bit量子化方式
    bnb_4bit_use_double_quant=True,  # 量子化情報もさらに圧縮してVRAM使用量を少し減らす
    bnb_4bit_compute_dtype=torch.float16,  # 4bit重みを使った計算時はfloat16で計算
)


model = AutoModelForCausalLM.from_pretrained(  # Thinkingモデル本体をHugging Faceから読み込み
    model_name,  # どのモデルを読むかを指定
    device_map="auto",  # GPU/CPUのどこにモデルを置くかを自動で
    quantization_config=quantization_config,  # 上で作った4bit量子化設定
    trust_remote_code=True,  # LLM-jp独自コードを使うために必要
)


messages = [  # チャット形式の入力を用意
    {
        "role": "user",  # ユーザーからの発話であることを表す
        "content": "あなたにとって、お昼ご飯とは？",  # 質問文
    },
]


prompt = tokenizer.apply_chat_template(  # Thinkingモデル用のチャットテンプレートに変換
    messages,  # 上で作った会話メッセージを渡
    tokenize=False,  # ここではまだトークン化せず、文字列としてpromptを作る
    add_generation_prompt=True,  # assistantが返答を始めるための印を末尾に追加
    reasoning_effort="medium",  # 思考の強さを指定"low", "medium", "high" から選ぶ
)


inputs = tokenizer(  # prompt文字列をモデルが扱えるトークンIDに変換
    prompt,  # チャットテンプレート適用済みの入力
    return_tensors="pt",  # PyTorch形式のテンソルとして返
).to(model.device)  # 入力テンソルをモデルと同じGPU/CPU上に移動


with torch.inference_mode():  # 推論専用モードにして、勾配計算を止めてメモリ使用量を減らす
    output_tensor = model.generate(  # モデルに回答を生成
        **inputs,  # tokenizerが作った入力テンソルをgenerateに渡す
        max_new_tokens=1024,  # 最大で新しく1024トークン生成
        do_sample=True,  # 毎回少し違う出力になるように確率的に生成
        temperature=0.7,  # 値が高いほどランダム、低いほど無難な出力になりやすい
        top_p=0.9,  # 確率上位90%ぶんの候補から次トークンを選ぶ
        pad_token_id=tokenizer.eos_token_id,  # paddingが必要な場合はEOSトークンを
    )


generated_ids = output_tensor[0][inputs["input_ids"].shape[1] :]  # 入力部分を除き、生成された部分だけ取り出す


response = tokenizer.decode(  # 生成されたトークンID列を文字列に戻す
    generated_ids,  # 入力を除いた生成部分
    skip_special_tokens=False,  # Thinkingの構造をparserに渡すため、特殊トークンも残す
)


parsed = tokenizer.parse_response(response)  # LLM-jp付属のparserでthinkingとcontentを分ける


print("--- Thinking ---")  # 思考部分の見出しを表示
print(parsed.get("thinking"))  # モデルのthinking部分を表示


print("\n--- Content ---")  # 最終回答部分の見出しを表示
print(parsed.get("content"))  # モデルの最終回答部分を表示
