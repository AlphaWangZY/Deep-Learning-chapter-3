import numpy as np
import collections
import torch
import torch.optim as optim
import rnn  # 修正导入

import os

start_token = "G"
end_token = "E"
batch_size = 64

# 定义设备 (GPU or CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前使用的计算设备: {device}")


def process_poems1(file_name):
    # (此部分代码保持你的原样，无需变动)
    poems = []
    with open(
        file_name,
        "r",
        encoding="utf-8",
    ) as f:
        for line in f.readlines():
            try:
                title, content = line.strip().split(":")
                content = content.replace(" ", "")
                if (
                    "_" in content
                    or "(" in content
                    or "（" in content
                    or "《" in content
                    or "[" in content
                    or start_token in content
                    or end_token in content
                ):
                    continue
                if len(content) < 5 or len(content) > 80:
                    continue
                content = start_token + content + end_token
                poems.append(content)
            except ValueError as e:
                pass
    poems = sorted(poems, key=lambda line: len(line))
    all_words = []
    for poem in poems:
        all_words += [word for word in poem]
    counter = collections.Counter(all_words)
    count_pairs = sorted(counter.items(), key=lambda x: -x[1])
    words, _ = zip(*count_pairs)
    words = words[: len(words)] + (" ",)
    word_int_map = dict(zip(words, range(len(words))))
    poems_vector = [list(map(word_int_map.get, poem)) for poem in poems]
    return poems_vector, word_int_map, words


# (process_poems2 代码略，保持原样即可)


def generate_batch(batch_size, poems_vec, word_to_int):
    # 使用词表外的索引作为填充符 (PAD)
    PAD_ID = len(word_to_int)
    n_chunk = len(poems_vec) // batch_size
    x_batches = []
    y_batches = []

    for i in range(n_chunk):
        start_index = i * batch_size
        end_index = start_index + batch_size
        batch_data = poems_vec[start_index:end_index]

        # 找到当前 batch 中的最大长度
        max_len = max([len(row) for row in batch_data])

        x_data = []
        y_data = []

        for row in batch_data:
            # 标准的语言模型错位：x 为前 N-1 个字，y 为后 N-1 个字
            x = row[:-1]
            y = row[1:]

            # 动态填充到最大长度 (max_len - 1)
            x_pad = x + [PAD_ID] * (max_len - 1 - len(x))
            y_pad = y + [PAD_ID] * (max_len - 1 - len(y))

            x_data.append(x_pad)
            y_data.append(y_pad)

        x_batches.append(np.array(x_data, dtype=np.int64))
        y_batches.append(np.array(y_data, dtype=np.int64))

    return x_batches, y_batches


def run_training(model_type="LSTM"):
    poems_vector, word_to_int, vocabularies = process_poems1(
        os.path.join(os.path.dirname(__file__), "poems.txt")
    )
    print("finish loading data")
    BATCH_SIZE = 100
    PAD_ID = len(word_to_int)  # 获取 PAD 的索引

    torch.manual_seed(5)
    word_embedding = rnn.word_embedding(
        vocab_length=len(word_to_int) + 1, embedding_dim=100
    )
    rnn_model = rnn.RNN_model(
        batch_sz=BATCH_SIZE,
        vocab_len=len(word_to_int) + 1,
        word_embedding=word_embedding,
        embedding_dim=100,
        lstm_hidden_dim=128,
        rnn_type=model_type,
    )

    rnn_model = rnn_model.to(device)
    optimizer = optim.RMSprop(rnn_model.parameters(), lr=0.01)

    # 核心：配置忽略索引，不计算 PAD 字符的 Loss
    loss_fun = torch.nn.NLLLoss(ignore_index=PAD_ID)

    for epoch in range(30):
        batches_inputs, batches_outputs = generate_batch(
            BATCH_SIZE, poems_vector, word_to_int
        )
        n_chunk = len(batches_inputs)

        for batch in range(n_chunk):
            # 将 numpy 数组转为 tensor 并送入 GPU
            # 现在的 x 形状为 (BATCH_SIZE, seq_len)
            x = torch.from_numpy(batches_inputs[batch]).to(device)
            y = torch.from_numpy(batches_outputs[batch]).to(device)

            optimizer.zero_grad()

            # 一次性计算整个 Batch 的前向传播
            pre = rnn_model(x)

            # 将 y 展平以匹配 pre 的形状 (batch_size * seq_len)
            y_flat = y.view(-1)

            # 计算整个 Batch 的平均 Loss
            loss = loss_fun(pre, y_flat)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(rnn_model.parameters(), 1)
            optimizer.step()

            # 打印日志简化，不再循环打印 100 次
            if batch % 10 == 0:
                print(
                    f"Epoch {epoch} | Batch {batch}/{n_chunk} | Loss: {loss.item():.4f}"
                )

                # 打印第一个样本的预测情况作为观察
                # if batch == 0:
                #     _, pre_indices = torch.max(pre, dim=1)
                #     # 恢复第一个样本的序列长度并打印前 15 个字
                #     seq_len = x.size(1)
                #     sample_pre = pre_indices[:seq_len].cpu().tolist()
                #     sample_y = y_flat[:seq_len].cpu().tolist()
                #     print("prediction:", sample_pre[:15])
                #     print("target    :", sample_y[:15])
                #     print("-" * 40)

            if batch % 20 == 0:
                torch.save(
                    rnn_model.state_dict(),
                    os.path.join(
                        os.path.dirname(__file__),
                        f"poem_generator_{model_type.lower()}",
                    ),
                )


def to_word(predict, vocabs, temperature=0.8):
    """
    使用温度采样替代 argmax 贪婪搜索
    predict: 形状为 (vocab_len,) 的 1D 数组，包含 log-softmax 后的对数概率
    """
    predict = np.array(predict)

    # 规避除以 0 的风险
    temperature = max(temperature, 1e-5)

    # 将对数概率除以温度，并用 exp 还原为未归一化的概率
    preds = np.exp(predict / temperature)

    # 归一化为标准的概率分布
    preds = preds / np.sum(preds)

    # 根据概率分布进行多项式采样
    probas = np.random.multinomial(1, preds, 1)
    sample = np.argmax(probas)

    if sample >= len(vocabs):
        sample = len(vocabs) - 1
    return vocabs[sample]


def pretty_print_poem(poem):
    # 直接使用 replace 替换掉头尾的标记符，放弃原来那个未被使用的 shige 列表
    clean_poem = poem.replace(start_token, "").replace(end_token, "")
    poem_sentences = clean_poem.split("。")
    for s in poem_sentences:
        # 稍微放宽长度限制，避免误杀合法的短句
        if s != "" and len(s) > 5:
            print(s + "。")


def gen_poem(begin_word, model_type="LSTM", temperature=0.7):
    poems_vector, word_int_map, vocabularies = process_poems1(
        os.path.join(os.path.dirname(__file__), "poems.txt")
    )
    word_embedding = rnn.word_embedding(
        vocab_length=len(word_int_map) + 1, embedding_dim=100
    )

    rnn_model = rnn.RNN_model(
        batch_sz=64,
        vocab_len=len(word_int_map) + 1,
        word_embedding=word_embedding,
        embedding_dim=100,
        lstm_hidden_dim=128,
        rnn_type=model_type,
    )

    rnn_model = rnn_model.to(device)
    rnn_model.load_state_dict(
        torch.load(
            os.path.join(
                os.path.dirname(__file__), f"poem_generator_{model_type.lower()}"
            )
        )
    )
    rnn_model.eval()  # 推理模式

    # 修复：必须以 start_token ('G') 开头，让模型进入熟悉的初始预测状态
    poem = start_token + begin_word
    word = begin_word

    while word != end_token and len(poem) < 30:
        input_data = np.array([word_int_map[w] for w in poem], dtype=np.int64)
        input_tensor = torch.from_numpy(input_data).unsqueeze(0).to(device)

        with torch.no_grad():
            output = rnn_model(input_tensor, is_test=True)

        # 传入 temperature 参数
        word = to_word(output.cpu().tolist()[-1], vocabularies, temperature=temperature)
        poem += word

    return poem


# ==========================================
# 训练与生成控制
# ==========================================
# 你可以通过修改这里的参数来决定训练 LSTM 还是 GRU
CURRENT_MODEL = "LSTM"

run_training(model_type=CURRENT_MODEL)  # 如果不是训练阶段，请注释这一行

# 补全4：生成诗歌的代码
start_words = ["日", "红", "山", "夜", "湖", "海", "月"]
for word in start_words:
    print(f"\n--- 以【{word}】开头的诗句 ({CURRENT_MODEL}) ---")
    pretty_print_poem(gen_poem(word, model_type=CURRENT_MODEL, temperature=0.7))
